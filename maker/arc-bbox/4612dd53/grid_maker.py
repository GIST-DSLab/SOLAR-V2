"""
ARC Task: 4612dd53 (RE-ARC) — LLM-generated grid_maker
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

VARIANTS = [
    {"horizontal_bar": True,  "remove_bar": False},
    {"horizontal_bar": False, "remove_bar": False},
    {"horizontal_bar": True,  "remove_bar": True},
    {"horizontal_bar": False, "remove_bar": True},
]


def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 2]
    bgc, col = random.sample(cols, 2)
    n_ex = num_examples if num_examples else 3
    if n_ex >= len(VARIANTS):
        examples = [dict(v) for v in VARIANTS]
        examples += [dict(random.choice(VARIANTS)) for _ in range(n_ex - len(VARIANTS))]
        random.shuffle(examples)
    else:
        examples = [dict(v) for v in random.sample(VARIANTS, n_ex)]
    plan = examples + [dict(random.choice(examples))]
    return {"bgc": bgc, "col": col, "instance_plan": plan}


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    if b < a:
        b = a
    lo = a + int(round((b - a) * diff_lb))
    hi = a + int(round((b - a) * diff_ub))
    lo, hi = max(a, min(lo, b)), max(a, min(hi, b))
    if hi < lo:
        lo, hi = hi, lo
    return random.randint(lo, hi)


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, col=None,
             horizontal_bar=None, remove_bar=None, **kwargs) -> dict:
    if bgc is None or col is None:
        cs = [c for c in range(10) if c != 2]
        bgc, col = random.sample(cs, 2)
    if horizontal_bar is None:
        horizontal_bar = random.choice((True, False))
    if remove_bar is None:
        remove_bar = random.choice((True, False))
    max_h = max(8, max_h)
    max_w = max(8, max_w)
    h = _unifint(diff_lb, diff_ub, (8, max_h))
    w = _unifint(diff_lb, diff_ub, (8, max_w))
    ih = _unifint(diff_lb, diff_ub, (5, h - 1))
    iw = _unifint(diff_lb, diff_ub, (5, w - 1))
    loci = random.randint(0, h - ih)
    locj = random.randint(0, w - iw)
    r0, c0, r1, c1 = loci, locj, loci + ih - 1, locj + iw - 1
    bx = set()
    for c in range(c0, c1 + 1):
        bx.add((r0, c)); bx.add((r1, c))
    for r in range(r0, r1 + 1):
        bx.add((r, c0)); bx.add((r, c1))
    if horizontal_bar:
        locc = random.randint(loci + 2, loci + ih - 3)
        br = [(locc, c) for c in range(c0 + 1, c1)]
    else:
        locc = random.randint(locj + 2, locj + iw - 3)
        br = [(r, locc) for r in range(r0 + 1, r1)]
    corners = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]
    crns = random.sample(corners, 3)
    rembx = sorted(bx - set(crns))
    onbr = random.sample(br, 2)
    rembr = sorted(set(br) - set(onbr))
    noccbx = _unifint(diff_lb, diff_ub, (0, len(rembx)))
    noccbr = _unifint(diff_lb, diff_ub, (0, len(rembr)))
    occbx = random.sample(rembx, noccbx)
    occbr = random.sample(rembr, noccbr)
    c = [[bgc] * w for _ in range(h)]
    for (r, cc) in bx:
        c[r][cc] = col
    for (r, cc) in br:
        c[r][cc] = col
    gi = [row[:] for row in c]
    go = [row[:] for row in c]
    for (r, cc) in occbx + occbr:
        gi[r][cc] = bgc
        go[r][cc] = 2
    if remove_bar:
        for (r, cc) in br:
            gi[r][cc] = bgc
            go[r][cc] = bgc
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    from collections import Counter
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    hi, wi = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    cols = [v for v in set(I.flatten().tolist()) if v != bgc]
    ops, sels = [], []
    if not cols:
        ops.append(34); sels.append([0, 0, hi - 1, wi - 1])
        return ops, sels
    col = min(cols, key=lambda v: int((I == v).sum()))
    rs, cs = np.where(I == col)
    r0, r1, c0, c1 = rs.min(), rs.max(), cs.min(), cs.max()

    def paint_runs(cells):
        # cells: ordered list along a straight line; paint maximal runs of bgc as rectangles
        run = []
        def flush():
            if run:
                ra = min(p[0] for p in run); rb = max(p[0] for p in run)
                ca = min(p[1] for p in run); cb = max(p[1] for p in run)
                ops.append(2); sels.append([int(ra), int(ca), int(rb - ra), int(cb - ca)])
        for (r, c) in cells:
            if I[r, c] == bgc:
                run.append((r, c))
            else:
                flush(); run = []
        flush()

    # frame: top, right, bottom, left
    paint_runs([(r0, c) for c in range(c0, c1 + 1)])
    paint_runs([(r, c1) for r in range(r0 + 1, r1)])
    paint_runs([(r1, c) for c in range(c0, c1 + 1)])
    paint_runs([(r, c0) for r in range(r0 + 1, r1)])

    # bar: col cells strictly inside the frame
    inner = [(r, c) for r, c in zip(rs, cs) if r0 < r < r1 and c0 < c < c1]
    if inner:
        rows = {p[0] for p in inner}
        colsx = {p[1] for p in inner}
        if len(rows) == 1:
            rr = next(iter(rows))
            paint_runs([(rr, c) for c in range(c0 + 1, c1)])
        elif len(colsx) == 1:
            cc = next(iter(colsx))
            paint_runs([(r, cc) for r in range(r0 + 1, r1)])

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
                        f"num_examples+1 ({num_examples + 1}) for task 4612dd53"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 4612dd53"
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
                                f"for task 4612dd53"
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
                    f"Failed to build a complete episode for task 4612dd53 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"4612dd53-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
