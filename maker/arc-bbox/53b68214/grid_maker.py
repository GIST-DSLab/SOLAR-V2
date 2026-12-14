"""
ARC Task: 53b68214 (RE-ARC) — LLM-generated grid_maker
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


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    if b < a:
        b = a
    lo = a + int(round((b - a) * diff_lb))
    hi = a + int(round((b - a) * diff_ub))
    lo = max(a, min(lo, b))
    hi = max(lo, min(hi, b))
    return random.randint(lo, hi)


def sample_colors(num_examples=None) -> dict:
    # Only the background colour matters to the rule; foreground colours are free.
    return {"bgc": random.choice(range(10))}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, **kwargs) -> dict:
    if bgc is None:
        bgc = random.choice(range(10))
    cols = list(range(10))
    max_w = max(8, min(30, max_w))
    while True:
        h = _unifint(diff_lb, diff_ub, (2, 6))
        w = _unifint(diff_lb, diff_ub, (8, max_w))
        remcols = [c for c in cols if c != bgc]
        ncols = _unifint(diff_lb, diff_ub, (1, 9))
        ccols = random.sample(remcols, ncols)
        oh = _unifint(diff_lb, diff_ub, (1, h // 2))
        ow = _unifint(diff_lb, diff_ub, (1, w // 2 - 1))
        bounds = [(i, j) for i in range(oh) for j in range(ow)]
        ncells = _unifint(diff_lb, diff_ub, (1, oh * ow))
        cells = random.sample(bounds, ncells)
        mi = min(i for i, j in cells)
        mj = min(j for i, j in cells)
        obj = [(random.choice(ccols), i - mi, j - mj) for i, j in cells]
        oh = max(i for _, i, _ in obj) + 1
        ow = max(j for _, _, j in obj) + 1
        locj = random.randint(0, w // 2)
        go = [[bgc] * w for _ in range(10)]
        hoffs = random.randint(0, ow // 2 + 1)
        for k in range(10 // oh + 1):
            for c, i, j in obj:
                r, cc = i + k * oh, j + locj + k * hoffs
                if 0 <= r < 10 and 0 <= cc < w:
                    go[r][cc] = c
        if len(set(v for row in go[h:] for v in row)) > 1:
            break
    gi = [row[:] for row in go[:h]]
    if random.choice((True, False)):
        gi = [row[::-1] for row in gi]
        go = [row[::-1] for row in go]
    return {"input": gi, "output": go}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    # background = majority colour (the pattern always covers well under half the grid)
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    fg = {(r, c): int(I[r, c]) for r in range(hi) for c in range(wi) if I[r, c] != bgc}

    # Repetition vector: smallest row period dr (then smallest |dc|) such that every
    # pattern cell reappears (same colour) shifted by (dr, dc), and has a predecessor
    # at (-dr, -dc), wherever that position is still on the input grid.
    best = None
    for dr in range(1, hi):
        for dc in sorted(range(-(wi - 1), wi), key=lambda x: (abs(x), x)):
            ok = True
            hits = 0
            for (r, c), v in fg.items():
                rr, cc = r + dr, c + dc
                if rr < hi and 0 <= cc < wi:
                    if fg.get((rr, cc)) != v:
                        ok = False
                        break
                    hits += 1
                pr, pc = r - dr, c - dc
                if pr >= 0 and 0 <= pc < wi and fg.get((pr, pc)) != v:
                    ok = False
                    break
            if ok and hits > 0:
                best = (dr, dc)
                break
        if best is not None:
            break
    if best is None:
        best = (hi, 0)
    dr, dc = best

    H = 10
    ops, sels = [], []
    grid = np.zeros((H, wi), dtype=int)
    grid[:hi, :] = I

    # 1. extend the canvas downward to 10 rows (full rectangle)
    ops.append(33); sels.append([0, 0, H - 1, wi - 1])
    if bgc != 0:
        # the newly added rows: one full rectangle laid down as background
        ops.append(bgc); sels.append([hi, 0, H - 1 - hi, wi - 1])
        grid[hi:, :] = bgc

    # 2. continue the pattern: paint each successive shifted copy (k = 1, 2, ...)
    #    in the new rows, one copy at a time, as horizontal same-colour runs.
    for k in range(1, 10):
        cells = {}
        for (r, c), v in fg.items():
            rr, cc = r + k * dr, c + k * dc
            if hi <= rr < H and 0 <= cc < wi and grid[rr, cc] != v:
                cells[(rr, cc)] = v
        if not cells:
            continue
        for rr in sorted(set(r for r, _ in cells)):
            cs = sorted(c for r, c in cells if r == rr)
            i = 0
            while i < len(cs):
                j = i
                v = cells[(rr, cs[i])]
                while (j + 1 < len(cs) and cs[j + 1] == cs[j] + 1
                       and cells[(rr, cs[j + 1])] == v):
                    j += 1
                # run of cells rr, cs[i]..cs[j] is a full rectangle of colour v
                ops.append(v); sels.append([rr, cs[i], 0, cs[j] - cs[i]])
                grid[rr, cs[i]:cs[j] + 1] = v
                i = j + 1

    ops.append(34); sels.append([0, 0, H - 1, wi - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 53b68214"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 53b68214"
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
                                f"for task 53b68214"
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
                    f"Failed to build a complete episode for task 53b68214 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"53b68214-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
