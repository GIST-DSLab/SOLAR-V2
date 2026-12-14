"""
ARC Task: 90f3ed37 (RE-ARC) — LLM-generated grid_maker
"""
from __future__ import annotations

import inspect

import sys
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

SOLAR_ROOT = Path(__file__).resolve().parents[3]
if str(SOLAR_ROOT) not in sys.path:
    sys.path.insert(0, str(SOLAR_ROOT))

REARC_ROOT = SOLAR_ROOT / "re-arc"
_rs = str(REARC_ROOT)
while _rs in sys.path:
    sys.path.remove(_rs)
sys.path.insert(0, _rs)

from maker.base_grid_maker import BaseGridMaker

import importlib
for _m in ["utils", "dsl", "generators"]:
    if _m in sys.modules:
        del sys.modules[_m]
from utils import *  # noqa: F401,F403  (unifint, choice, sample, etc.)
from dsl import *    # noqa: F401,F403

# ── LLM-generated: sample_colors / generate / derive_operations ───────────────
import random
import numpy as np
from collections import Counter


def sample_colors(num_examples=None) -> dict:
    cols = [0, 2, 3, 4, 5, 6, 7, 8, 9]
    bgc, fgc = random.sample(cols, 2)
    return {"bgc": bgc, "fgc": fgc}


def _unifint(lb, ub, rng):
    a, b = rng
    if b <= a:
        return a
    d = random.uniform(lb, ub)
    return min(b, max(a, int(round(a + d * (b - a)))))


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0, fgc=5) -> dict:
    randint = random.randint

    def shift(s, d):
        return {(i + d[0], j + d[1]) for i, j in s}

    def cells(hh, ww):
        return [(i, j) for i in range(hh) for j in range(ww)]

    for _ in range(1000):
        h = _unifint(diff_lb, diff_ub, (8, max(8, max_h)))
        w = _unifint(diff_lb, diff_ub, (8, max(8, max_w)))
        pathh = _unifint(diff_lb, diff_ub, (1, max(1, h // 4)))
        pathh = _unifint(diff_lb, diff_ub, (pathh, max(1, h // 4)))
        Lp = _unifint(diff_lb, diff_ub, (1, w // 7))
        Rp = _unifint(diff_lb, diff_ub, (1, w // 7))
        hh = randint(1, pathh)
        Linds = cells(hh, Lp)
        Rinds = cells(hh, Rp)
        lpatsd = _unifint(diff_lb, diff_ub, (0, (hh * Lp) // 2))
        rpatsd = _unifint(diff_lb, diff_ub, (0, (hh * Rp) // 2))
        lpats = random.choice((lpatsd, hh * Lp - lpatsd))
        rpats = random.choice((rpatsd, hh * Rp - rpatsd))
        lpats = min(max(Lp, lpats), hh * Lp)
        rpats = min(max(Rp, rpats), hh * Rp)
        lpat = set(random.sample(Linds, lpats))
        rpat = set(random.sample(Rinds, rpats))
        midpatw = randint(0, max(0, w - 2 * Lp - 2 * Rp))
        if midpatw == 0 or Lp == hh == 1:
            midpat = set(); midpatw = 0
        else:
            midpat = set(random.sample(cells(hh, midpatw), randint(midpatw, hh * midpatw)))
        if shift(midpat, (0, 2 * Lp - midpatw)).issubset(lpat):
            midpat = set(); midpatw = 0
        # every pattern row must be non-empty within the never-cut prefix so each band spans hh rows
        if {i for i, j in lpat | midpat} != set(range(hh)):
            continue
        loci = randint(0, h - pathh)
        lplac = shift(lpat, (loci, 0)) | shift(lpat, (loci, Lp))
        mplac = shift(midpat, (loci, 2 * Lp))
        rplac = shift(rpat, (loci, 2 * Lp + midpatw)) | shift(rpat, (loci, 2 * Lp + midpatw + Rp))
        sp = 2 * Lp + midpatw + Rp
        for k in range(w // Lp + 1):
            lplac |= shift(lpat, (loci, -k * Lp))
        for k in range(w // Rp + 1):
            rplac |= shift(rpat, (loci, sp + k * Rp))
        pat = lplac | mplac | rplac
        patn = shift(pat, (-loci, 0))
        gi = np.full((h, w), bgc, dtype=int)

        def fill(g, c, s):
            for i, j in s:
                if 0 <= i < h and 0 <= j < w:
                    g[i, j] = c

        fill(gi, fgc, pat)
        options = set(range(0, h - pathh + 1)) - set(range(loci - pathh - 1, loci + 2 * pathh))
        nplacements = _unifint(diff_lb, diff_ub, (1, max(1, len(options) // pathh)))
        go = gi.copy()
        for k in range(nplacements):
            if len(options) == 0:
                break
            locii = random.choice(sorted(options))
            options -= set(range(locii - pathh - 1, locii + 2 * pathh))
            hoffs = randint(0, max(Rp, w - sp - 2))
            cutoffopts = list(range(2 * Lp + midpatw, 2 * Lp + midpatw + hoffs + 1))[::-1]
            idx = _unifint(diff_lb, diff_ub, (0, len(cutoffopts) - 1))
            cutoff = cutoffopts[idx]
            patnc = {(i, j) for i, j in patn if j <= cutoff}
            fill(go, 1, shift(patn, (locii, hoffs)))
            fill(gi, fgc, shift(patnc, (locii, hoffs)))
            fill(go, fgc, shift(patnc, (locii, hoffs)))
        if not (go == 1).any():
            continue
        # learnability: the completion must be uniquely recoverable from the input
        try:
            ops, sels = derive_operations(gi, go)
            g = gi.copy()
            for op, (r, c, dh, dw) in zip(ops[:-1], sels[:-1]):
                g[r:r + dh + 1, c:c + dw + 1] = op
            if not np.array_equal(g, go):
                continue
        except Exception:
            continue
        return {"input": gi.tolist(), "output": go.tolist()}
    raise RuntimeError("generation failed")


def _bands(I, fgc):
    rows = [r for r in range(I.shape[0]) if (I[r] == fgc).any()]
    bands, cur = [], []
    for r in rows:
        if cur and r != cur[-1] + 1:
            bands.append(cur); cur = []
        cur.append(r)
    if cur:
        bands.append(cur)
    return bands


def _offsets(T, B):
    # B is the template T shifted right by d and truncated after its rightmost cell
    hh, w = T.shape
    rb = int(np.where(B.any(axis=0))[0].max())
    res = []
    for d in range(0, w):
        if d > rb:
            break
        ok = True
        for c in range(d, rb + 1):
            if not np.array_equal(B[:, c], T[:, c - d]):
                ok = False; break
        if ok:
            res.append(d)
    return res, rb


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    # background: dominant color across the episode's inputs; pattern color: the other one
    cnt = Counter(I.flatten().tolist())
    if examples:
        for ex in examples:
            cnt.update(np.asarray(ex[0]).flatten().tolist())
    present = set(np.unique(I).tolist())
    bgc = max(present, key=lambda c: cnt[c])
    others = [c for c in present if c != bgc]
    fgc = min(others, key=lambda c: int((I == c).sum()))

    bands = _bands(I, fgc)
    masks = [(I[b[0]:b[-1] + 1] == fgc) for b in bands]

    def key(k):
        m = masks[k]
        return (int(np.where(m.any(axis=0))[0].max()), int(m.any(axis=0).sum()), int(m.sum()))

    # the template is the complete band (reaches furthest right)
    t = max(range(len(bands)), key=key)
    T = masks[t]
    ops, sels = [], []
    for k, b in enumerate(bands):
        if k == t or len(b) != len(bands[t]):
            continue
        ds, rb = _offsets(T, masks[k])
        if not ds:
            continue
        d = min(ds)
        # continue this truncated band to the right with color 1, following the template
        for i, r in enumerate(b):
            c = rb + 1
            while c < wi:
                if T[i, c - d]:
                    c0 = c
                    while c < wi and T[i, c - d]:
                        c += 1
                    ops.append(1); sels.append([r, c0, 0, c - 1 - c0])  # full 1-row run
                else:
                    c += 1
    if len(ops) == 0:
        raise ValueError("nothing to complete")
    ops.append(34); sels.append([0, 0, hi - 1, wi - 1])
    return ops, sels


# ── GridMaker ─────────────────────────────────────────────────────────────────

class GridMaker(BaseGridMaker):

    def parse(self, **kwargs) -> List[Tuple[
        List[NDArray], List[NDArray],
        List[NDArray], List[NDArray],
        Dict[str, Any],
    ]]:
        num_samples  = kwargs.get("num_samples", 1)
        num_examples = kwargs.get("num_examples", 3)
        max_h, max_w = kwargs.get("max_grid_dim", [30, 30])
        dataset = []

        for _sn in range(num_samples):
            # Episode-level retry: if 10 attempts at some instance all fail, that's
            # transient (bad luck with the generator's randomness) — retry the WHOLE
            # episode from scratch (fresh colors/instance plan) up to 5 times, rather
            # than silently continuing with a partial episode (fewer examples than
            # requested, or a missing test instance with operations=[]/selections=[]
            # quietly appended as if it were a normal sample).
            for _episode_attempt in range(5):
                pr_in:  List[NDArray] = []
                pr_out: List[NDArray] = []
                ex_in:  List[NDArray] = []
                ex_out: List[NDArray] = []
                ops:  List[int]       = []
                sels: List[List[int]] = []

                # sample color roles once per episode → consistent across all instances
                # sample_colors() may optionally accept num_examples (to pre-plan
                # per-instance categories) — call it either way for compatibility
                # with grid_makers generated before this parameter existed.
                if "num_examples" in inspect.signature(sample_colors).parameters:
                    colors = sample_colors(num_examples=num_examples)
                else:
                    colors = sample_colors()

                # Plans are consumed by INDEX, not mutated: retries for instance j
                # must receive the same variant. category_plan is retained as a
                # backwards-compatible single-key form; new makers use kwargs dict entries.
                category_plan = colors.pop("category_plan", None) if isinstance(colors, dict) else None
                instance_plan = colors.pop("instance_plan", None) if isinstance(colors, dict) else None
                if category_plan is not None and instance_plan is not None:
                    raise ValueError(
                        "sample_colors must return only one of category_plan/instance_plan"
                    )
                if category_plan is not None and len(category_plan) != num_examples + 1:
                    # A wrong plan length is a deterministic bug in sample_colors(),
                    # not bad luck — retrying the episode won't fix it. Fail loudly
                    # instead of clamping the index and silently reusing an entry.
                    raise ValueError(
                        f"category_plan length {len(category_plan)} != "
                        f"num_examples+1 ({num_examples + 1}) for task 90f3ed37"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 90f3ed37"
                        )
                    if any(not isinstance(entry, dict) for entry in instance_plan):
                        raise ValueError("every instance_plan entry must be a kwargs dict")
                    if instance_plan[-1] not in instance_plan[:-1]:
                        raise ValueError(
                            "instance_plan test variant must appear among the examples"
                        )

                try:
                    j = 0
                    while j < num_examples + 1:
                        ok = False
                        for _ in range(10):
                            try:
                                call_kwargs = dict(colors)
                                if instance_plan is not None:
                                    call_kwargs.update(instance_plan[j])
                                elif category_plan is not None:
                                    call_kwargs["category"] = category_plan[j]
                                r = generate(
                                    random.uniform(0.2, 0.5),
                                    random.uniform(0.5, 0.8),
                                    max_h, max_w,
                                    **call_kwargs,
                                )
                                I = np.array(r["input"],  dtype=np.uint8)
                                O = np.array(r["output"], dtype=np.uint8)
                                # enforce max_grid_dim — skip oversized grids
                                if I.shape[0] > max_h or I.shape[1] > max_w:
                                    continue
                                if O.shape[0] > max_h or O.shape[1] > max_w:
                                    continue
                                ok = True
                                break
                            except (IndexError, ValueError, KeyError):
                                continue
                        if not ok:
                            raise RuntimeError(
                                f"Failed to generate instance {j} after 10 attempts "
                                f"for task 90f3ed37"
                            )
                        if j == num_examples:
                            pr_in.append(I)
                            pr_out.append(O)
                            ops, sels = derive_operations(I, O)
                        else:
                            ex_in.append(I)
                            ex_out.append(O)
                        j += 1
                    break  # episode complete
                except RuntimeError:
                    continue
            else:
                raise RuntimeError(
                    f"Failed to build a complete episode for task 90f3ed37 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"90f3ed37-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
