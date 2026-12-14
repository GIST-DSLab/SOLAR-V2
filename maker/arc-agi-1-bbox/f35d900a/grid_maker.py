"""
ARC Task: f35d900a (RE-ARC) — LLM-generated grid_maker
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

def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 5]
    bgc, c1, c2 = random.sample(cols, 3)
    return {"bgc": bgc, "c1": c1, "c2": c2}

def _box_info(h, w, loci, locj, oh, ow):
    r0, c0, r1, c1_ = loci, locj, loci + oh - 1, locj + ow - 1
    bx = set()
    for r in range(r0, r1 + 1):
        bx.add((r, c0)); bx.add((r, c1_))
    for c in range(c0, c1_ + 1):
        bx.add((r0, c)); bx.add((r1, c))
    crns = [(r0, c0), (r0, c1_), (r1, c0), (r1, c1_)]
    return bx, crns

def _fives(bx, crns):
    out = []
    for cr in crns:
        rem = [x for x in crns if x != cr]
        cells = []
        for (i, j) in bx:
            d = abs(i - cr[0]) + abs(j - cr[1])
            if d <= min(abs(i - a) + abs(j - b) for a, b in rem) and d > 1 and d % 2 == 0:
                cells.append((d, i, j))
        cells.sort()
        out.append((cr, [(i, j) for _, i, j in cells]))
    return out

def generate(diff_lb, diff_ub, max_h, max_w, bgc, c1, c2, **kw) -> dict:
    def unifint(lo, hi):
        if hi <= lo:
            return lo
        a = lo + int(round(diff_lb * (hi - lo)))
        b = lo + int(round(diff_ub * (hi - lo)))
        return random.randint(min(a, b), max(a, b))
    h = unifint(4, max(4, max_h))
    w = unifint(4, max(4, max_w))
    oh = unifint(4, h)
    ow = unifint(4, w)
    loci = random.randint(0, h - oh)
    locj = random.randint(0, w - ow)
    bx, crns = _box_info(h, w, loci, locj, oh, ow)
    ul, ur, ll, lr = crns
    gi = [[bgc] * w for _ in range(h)]
    for (r, c) in (ul, lr):
        gi[r][c] = c1
    for (r, c) in (ur, ll):
        gi[r][c] = c2
    go = [row[:] for row in gi]
    def nb(p):
        return [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                if (a or b) and 0 <= p[0] + a < h and 0 <= p[1] + b < w]
    for (r, c) in nb(ur) + nb(ll):
        go[r][c] = c1
    for (r, c) in nb(ul) + nb(lr):
        go[r][c] = c2
    for _, cells in _fives(bx, crns):
        for (r, c) in cells:
            go[r][c] = 5
    return {"input": gi, "output": go}

def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    vals, cnts = np.unique(I, return_counts=True)
    bgc = int(vals[np.argmax(cnts)])   # only 4 marker cells on a >=4x4 grid -> bg is majority
    pts = [(r, c) for r in range(hi) for c in range(wi) if I[r, c] != bgc]
    rows = sorted({r for r, _ in pts}); cols = sorted({c for _, c in pts})
    r0, r1, c0, c1_ = rows[0], rows[-1], cols[0], cols[-1]
    bx, crns = _box_info(hi, wi, r0, c0, r1 - r0 + 1, c1_ - c0 + 1)
    colors = sorted({int(I[p]) for p in pts})
    ops, sels = [], []
    # 1) ring of the OTHER corner colour around each corner (clipped to grid);
    #    each rectangle is fully part of the ring (centre cell never touched)
    for (r, c) in crns:
        oth = colors[0] if int(I[r, c]) == colors[1] else colors[1]
        ca, cb = max(0, c - 1), min(wi - 1, c + 1)
        for rr in (r - 1, r + 1):          # full 3-wide rows above / below
            if 0 <= rr < hi:
                ops.append(oth); sels.append([rr, ca, 0, cb - ca])
        for cc in (c - 1, c + 1):          # single side cells on the corner row
            if 0 <= cc < wi:
                ops.append(oth); sels.append([r, cc, 0, 0])
    # 2) grey dots along the box edges, outward from each corner
    done = set()
    for _, cells in _fives(bx, crns):
        for (r, c) in cells:
            if (r, c) in done:      # equidistant cell already marked by the other corner
                continue
            done.add((r, c))
            ops.append(5); sels.append([r, c, 0, 0])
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
                        f"num_examples+1 ({num_examples + 1}) for task f35d900a"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task f35d900a"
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
                                f"for task f35d900a"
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
                    f"Failed to build a complete episode for task f35d900a "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"f35d900a-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
