"""
ARC Task: 9f236235 (RE-ARC) — LLM-generated grid_maker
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
from collections import Counter
import numpy as np


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    if b < a:
        b = a
    d = random.uniform(diff_lb, diff_ub)
    return min(b, max(a, round(a + (b - a) * d)))


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc = random.choice(cols)
    frontcol = random.choice([c for c in cols if c != bgc])
    return {"bgc": bgc, "frontcol": frontcol}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, frontcol=None, **kw) -> dict:
    cols = list(range(10))
    if bgc is None:
        bgc = random.choice(cols)
    if frontcol is None:
        frontcol = random.choice([c for c in cols if c != bgc])
    remcols = [c for c in cols if c != frontcol]
    numh = _unifint(diff_lb, diff_ub, (2, max(2, min(14, (max_h + 1) // 2))))
    numw = _unifint(diff_lb, diff_ub, (2, max(2, min(14, (max_w + 1) // 2))))
    h = _unifint(diff_lb, diff_ub, (1, max(1, (max_h + 1) // numh - 1)))
    w = _unifint(diff_lb, diff_ub, (1, max(1, (max_w + 1) // numw - 1)))
    numcells = _unifint(diff_lb, diff_ub, (1, numh * numw))
    cands = [(a, b) for a in range(numh) for b in range(numw)]
    locs = set(random.sample(cands, numcells))
    H, W = h * numh + numh - 1, w * numw + numw - 1
    gi = [[frontcol] * W for _ in range(H)]
    go = [[bgc] * numw for _ in range(numh)]
    for (a, b) in cands:
        col = random.choice(remcols) if (a, b) in locs else bgc
        for i in range(h):
            for j in range(w):
                gi[a * (h + 1) + i][b * (w + 1) + j] = col
        go[a][b] = col
    go = [row[::-1] for row in go]
    return {"input": gi, "output": go}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    # Separator lines are the fully constant rows / columns
    # (block cells never use frontcol, and every block row is crossed by separator columns).
    sep_r = [r for r in range(H) if len(set(I[r].tolist())) == 1]
    sep_c = [c for c in range(W) if len(set(I[:, c].tolist())) == 1]
    h = sep_r[0]
    w = sep_c[0]
    numh = (H + 1) // (h + 1)
    numw = (W + 1) // (w + 1)
    cell = np.array([[I[a * (h + 1), b * (w + 1)] for b in range(numw)]
                     for a in range(numh)])

    ops, sels = [], []
    # 1. Shrink the canvas to one pixel per block (full-rectangle crop of the top-left corner).
    ops.append(33); sels.append([0, 0, numh - 1, numw - 1])
    g = np.zeros((numh, numw), dtype=int)
    sub = I[:numh, :numw]
    g[sub != 0] = sub[sub != 0]

    # 2. Lay a base of the most common block colour over the whole canvas (full rectangle).
    base = Counter(cell.flatten().tolist()).most_common(1)[0][0]
    if (g != base).any():
        ops.append(int(base)); sels.append([0, 0, numh - 1, numw - 1])
        g[:, :] = base

    # 3. Write each block's colour into its pixel, block by block.
    for a in range(numh):
        for b in range(numw):
            c = int(cell[a, b])
            if g[a, b] != c:
                ops.append(c); sels.append([a, b, 0, 0])
                g[a, b] = c

    # 4. Mirror left<->right over the whole canvas (full rectangle).
    if not np.array_equal(g, g[:, ::-1]):
        ops.append(26); sels.append([0, 0, numh - 1, numw - 1])
        g = g[:, ::-1]

    ops.append(34); sels.append([0, 0, numh - 1, numw - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 9f236235"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 9f236235"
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
                                f"for task 9f236235"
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
                    f"Failed to build a complete episode for task 9f236235 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"9f236235-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
