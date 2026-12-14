"""
ARC Task: 32597951 (RE-ARC) — LLM-generated grid_maker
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
    cols = [c for c in range(10) if c != 3]
    bgc, noisec, fgc = random.sample(cols, 3)
    return {"bgc": bgc, "noisec": noisec, "fgc": fgc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, noisec=None, fgc=None) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b < a:
            b = a
        lo = a + (b - a) * lb
        hi = a + (b - a) * ub
        return int(round(random.uniform(lo, hi)))

    if bgc is None or noisec is None or fgc is None:
        cols = [c for c in range(10) if c != 3]
        bgc, noisec, fgc = random.sample(cols, 3)

    H = max(10, min(30, max_h))
    W = max(10, min(30, max_w))
    for _ in range(200):
        h = unifint(diff_lb, diff_ub, (10, H))
        w = unifint(diff_lb, diff_ub, (10, W))
        ih = unifint(diff_lb, diff_ub, (2, h // 2))
        iw = unifint(diff_lb, diff_ub, (2, w // 2))
        g = np.full((h, w), bgc, dtype=int)
        inds = [(i, j) for i in range(h) for j in range(w)]
        ndev = unifint(diff_lb, diff_ub, (1, (h * w) // 2))
        num = random.choice((ndev, h * w - ndev))
        num = min(max(num, 0), h * w)
        for (i, j) in random.sample(inds, num):
            g[i, j] = noisec
        loci = random.randint(0, h - ih)
        locj = random.randint(0, w - iw)
        tofill = [(i, j) for i in range(loci, loci + ih) for j in range(locj, locj + iw)
                  if g[i, j] == bgc]
        if not tofill:
            continue
        gi = g.copy()
        for (i, j) in tofill:
            gi[i, j] = fgc
        r0 = min(i for i, _ in tofill); r1 = max(i for i, _ in tofill)
        c0 = min(j for _, j in tofill); c1 = max(j for _, j in tofill)
        go = gi.copy()
        for i in range(r0, r1 + 1):
            for j in range(c0, c1 + 1):
                if gi[i, j] == noisec:
                    go[i, j] = 3
        return {"input": gi.tolist(), "output": go.tolist()}
    raise RuntimeError("generation failed")


def _bbox(I, c):
    rs, cs = np.where(I == c)
    if len(rs) == 0:
        return None
    return int(rs.min()), int(rs.max()), int(cs.min()), int(cs.max())


def _fgc_from_examples(examples):
    # The marker colour: the one whose bbox's other cells become 3 in every demonstration.
    if not examples:
        return None
    cand = None
    for (ei, eo) in examples:
        ei = np.asarray(ei, dtype=int); eo = np.asarray(eo, dtype=int)
        ok = set()
        for c in set(ei.flatten().tolist()):
            bb = _bbox(ei, c)
            if bb is None:
                continue
            r0, r1, c0, c1 = bb
            exp = ei.copy()
            sub = exp[r0:r1 + 1, c0:c1 + 1]
            sub[sub != c] = 3
            if np.array_equal(exp, eo):
                ok.add(c)
        cand = ok if cand is None else (cand & ok)
    if cand and len(cand) == 1:
        return next(iter(cand))
    return None


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    ops, sels = [], []

    present = set(I.flatten().tolist())
    fgc = _fgc_from_examples(examples)
    if fgc is None or fgc not in present:
        # verifier rule: colour whose bounding box has smallest area
        best = None
        for c in sorted(present):
            r0, r1, c0, c1 = _bbox(I, c)
            a = (r1 - r0 + 1) * (c1 - c0 + 1)
            if best is None or a < best[0]:
                best = (a, c)
        fgc = best[1]

    r0, r1, c0, c1 = _bbox(I, fgc)
    # Paint the non-marker cells inside the marker's bbox to 3, one horizontal run at a time.
    for r in range(r0, r1 + 1):
        c = c0
        while c <= c1:
            if I[r, c] != fgc and I[r, c] != 3:
                s = c
                while c + 1 <= c1 and I[r, c + 1] != fgc and I[r, c + 1] != 3:
                    c += 1
                ops.append(3); sels.append([r, s, 0, c - s])  # full rectangle run
            c += 1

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
                        f"num_examples+1 ({num_examples + 1}) for task 32597951"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 32597951"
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
                                f"for task 32597951"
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
                    f"Failed to build a complete episode for task 32597951 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"32597951-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
