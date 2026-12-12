"""Replay the Duo cold verification cache from ranked prefill routes, without model weights."""
from collections import Counter
import math

import numpy as np


# kLayerSlotWeight in qwen4_m6_hybrid_engine.mm is a float array promoted to double.
WEIGHTS = np.array([
    1.242, 1.045, 1.121, .924, 1.045, .970, .833, .879, .970, .970,
    .909, .970, 1.076, 1.076, 1.152, .864, .939, 1.061, 1.106, .667,
    .818, 1.045, 1.045, 1.091, .864, .985, 1.106, .939, 1.015, 1.000,
    .970, .864, .894, 1.015, 1.015, 1.061, 1.091, 1.076, 1.121, 1.167,
], np.float32).astype(float)


DIVERSE_LAYERS = (0, 14, 39)
DIVERSE_TARGETS = (144, 160, 192)


def _redistribute(slots, size, budget, target):
    """Match q4h_diverse_layout, including first-layer tie breaks."""
    selected = np.isin(np.arange(len(slots)), DIVERSE_LAYERS)
    if np.any(slots[selected] > target):
        raise ValueError("Requested layout would shrink a selected layer")
    new = np.where(selected, target, slots)
    remaining = budget - int(new @ size)
    while remaining < 0:
        donors = ~selected & (new > 96)
        if not donors.any():
            raise ValueError("Cannot fit the requested layout at the 96-slot floor")
        i = np.argmin(np.where(donors, slots - new, np.inf))
        new[i] -= 1
        remaining += size[i]
    while True:
        fits = (new < slots) & (size <= remaining)
        if not fits.any():
            return new
        i = np.argmax(np.where(fits, slots - new, -np.inf))
        new[i] += 1
        remaining -= size[i]


def compute_layer_slots(exp_bytes, cache_mib=4160, *, rows, diverse_slots=0):
    """Use pre-aligned slot sizes or one gate/up/down size triple per layer."""
    size = np.asarray(exp_bytes)
    if (size.shape not in ((40,), (40, 3)) or size.dtype.kind not in "iu"
            or np.any(size <= 0) or np.any(size > 2**24) or not 1 <= rows <= 12):
        raise ValueError("Expected 40 expert sizes and a verification width from 1 to 12")
    size = size.astype(np.int64)
    if size.ndim == 2:
        size = ((size + 255) // 256 * 256).sum(1)
    elif np.any(size % 256):
        raise ValueError("Supply aligned sizes or separate projection sizes")
    budget = cache_mib * 2**20
    base = budget / int(size.sum())
    if diverse_slots and (rows != 12 or diverse_slots not in DIVERSE_TARGETS or not 96 <= base < 256):
        raise ValueError("Expected a 12-row cache and a supported diverse layer capacity")
    if base < 32:
        raise ValueError("Budget too small for the verification cache")
    if base >= 256:
        return [256] * 40
    floor = 8 * rows if rows > 8 and base >= 8 * rows else 32
    target = base * WEIGHTS
    slots = np.clip(np.floor(target + .5).astype(int), floor, 256)
    remaining = budget - int(slots @ size)
    while remaining < 0:
        i = np.argmax(np.where(slots > floor, slots - target, -np.inf))
        slots[i] -= 1
        remaining += size[i]
    while True:
        fits = (slots < 256) & (size <= remaining)
        if not fits.any():
            if diverse_slots:
                slots = _redistribute(slots, size, budget, int(diverse_slots))
            return slots.tolist()
        i = np.argmax(np.where(fits, target - slots, -np.inf))
        slots[i] += 1
        remaining -= size[i]


def passage_start(tokens):
    """Start of the optional 48-token reranking span for the first twelve layers."""
    if len(tokens) < 136:
        return None
    freq = Counter(tokens[:-40])
    query = set(tokens[-40:])
    positions = [i for i, t in enumerate(tokens[:-88]) if t in query and freq[t] <= 8]
    best, start = 3, None
    for i, first in enumerate(positions):
        terms = set()
        for pos in positions[i:]:
            if pos >= first + 48:
                break
            terms.add(tokens[pos])
            last = pos
        if len(terms) >= max(4, best):
            best = len(terms)
            start = max(0, first + int((last - first + 1 - 48) / 2))
    return start


def _routes(ids, widths):
    a = np.asarray(ids)
    if (a.ndim != 2 or a.shape[1] not in widths or not len(a) or a.dtype.kind not in "iu"
            or a.min() < 0 or a.max() > 255 or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0)):
        raise ValueError("Expected distinct, ranked expert IDs per row")
    return a.astype(np.int32)


class ClassLRUSim:
    """One layer. Keep scores for evicted IDs and FIFO order within each frequency class."""

    def __init__(self, n_slots):
        if not 1 <= n_slots <= 256:
            raise ValueError("Invalid layer capacity")
        self.n_slots = n_slots
        self.clock = 0
        self.crf = np.zeros(256, dtype=np.float32)
        self.last = np.full(256, -1, dtype=np.int64)
        self.classes = [dict() for _ in range(8)]
        self.resident = {}

    def cache_mask(self):
        mask = np.zeros(256, bool)
        mask[list(self.resident)] = True
        return mask

    def _acquire(self, e, increment, pinned):
        age = self.clock - self.last[e]
        if self.last[e] >= 0 and age > 0:
            self.crf[e] *= np.float32(2.0 ** (-int(age) / 128))
        self.crf[e] += increment
        self.last[e] = self.clock
        c = min(7, int(math.log2(self.crf[e])))
        if e in self.resident:
            del self.classes[self.resident[e]][e]
        elif len(self.resident) == self.n_slots:
            best, victim = -1, None
            for rank, queue in enumerate(self.classes):
                for candidate in queue:
                    if candidate in pinned:
                        continue
                    priority = (self.clock - self.last[candidate]) / (1 << rank)
                    if priority > best:
                        best, victim = priority, candidate
                    break
            del self.classes[self.resident.pop(victim)][victim]
        self.resident[e] = c
        self.classes[c][e] = None

    def seed_prefill(self, recent, *, passage=None, seed_cap=96, extra=4, diverse=False):
        """Supply final tile top 16 and optional matching passage top 8 for the same layer."""
        if self.clock or not 0 <= seed_cap <= 128 or not 0 <= extra <= 16:
            raise ValueError("Expected a cold cache and valid seed limits")
        recent = _routes(recent, (8, 16))
        rows = len(recent)
        if diverse and (self.n_slots not in DIVERSE_TARGETS or not extra or rows < 40):
            raise ValueError("Expanded admission requires a diverse layer and ranked router seeds")
        recent = recent[-40:]
        votes = np.bincount(recent[:, :8].ravel(), minlength=256)
        scale = 1
        if extra and rows >= 40:
            if recent.shape[1] != 16:
                raise ValueError("Router seeding requires ranks 9 through 16")
            scale = 5
            n = int(np.count_nonzero(votes)) + extra
            votes = scale * votes + np.bincount(recent[:, 8:].ravel(), minlength=256)
        else:
            n = int(np.count_nonzero(votes))
        # A passage may change which IDs win, never the number admitted.
        limit = self.n_slots if diverse else min(n, self.n_slots, seed_cap)
        n = min(limit, int(np.count_nonzero(votes)))
        if passage is not None:
            passage = _routes(passage, (8,))
            if len(passage) != 48:
                raise ValueError("Expected 48 passage rows")
            votes = 2 * votes + scale * np.bincount(passage.ravel(), minlength=256)
        for e in np.argsort(-votes, kind="stable")[:n][::-1]:
            self._acquire(int(e), 1, ())
        if n:
            self.clock += 1 if rows > 8 else rows

    def access_batch(self, top8_ids):
        """Update only after sampling the pre-demand mask, including any rejected drafts."""
        ids = _routes(top8_ids, (8,))
        pinned = dict.fromkeys(ids.ravel().tolist())
        if len(ids) > 12 or len(pinned) > self.n_slots:
            raise ValueError("Verification batch exceeds row or pin capacity")
        misses = []
        for e in pinned:
            if e in self.resident:
                self._acquire(e, 4, pinned)
            else:
                misses.append(e)
        for e in sorted(misses):
            self._acquire(e, 4, pinned)
        self.clock += len(ids)
        return len(misses)
