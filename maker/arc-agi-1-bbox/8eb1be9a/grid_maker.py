"""
ARC Task: 8eb1be9a (RE-ARC) — LLM-generated grid_maker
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
    # The rule depends only on the object's shape and its row period, not on its
    # colours. Only the background is fixed for the episode.
    bgc = random.choice(range(10))
    return {"bgc": bgc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, **kw) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b < a:
            b = a
        d = random.uniform(lb, ub)
        return int(round(a + (b - a) * d))

    if bgc is None:
        bgc = random.choice(range(10))
    h = unifint(diff_lb, diff_ub, (8, max(8, max_h)))
    w = unifint(diff_lb, diff_ub, (4, max(4, max_w)))
    oh = unifint(diff_lb, diff_ub, (2, max(2, h // 3)))
    ow = unifint(diff_lb, diff_ub, (2, w))
    bounds = [(i, j) for i in range(oh) for j in range(ow)]
    ncells = unifint(diff_lb, diff_ub, (2, max(2, (oh * ow) // 3 * 2)))
    cells = random.sample(bounds, ncells)
    mi = min(i for i, j in cells)
    mj = min(j for i, j in cells)
    cells = [(i - mi, j - mj) for i, j in cells]
    oh = max(i for i, j in cells) + 1
    ow = max(j for i, j in cells) + 1
    remcols = [c for c in range(10) if c != bgc]
    ncols = unifint(diff_lb, diff_ub, (1, 9))
    ccols = random.sample(remcols, ncols)
    obj = [(random.choice(ccols), (i, j)) for i, j in cells]
    loci = random.randint(0, h - oh)
    locj = random.randint(0, w - ow)
    gi = np.full((h, w), bgc, dtype=int)
    for c, (i, j) in obj:
        gi[i + loci, j + locj] = c
    go = gi.copy()
    for k in range(h // oh + 1):
        for s in (-oh * k, oh * k):
            for c, (i, j) in obj:
                r = i + loci + s
                if 0 <= r < h:
                    go[r, j + locj] = c
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape

    # Background: the canvas colour (by far the majority in every input).
    cnt = Counter(I.flatten().tolist())
    if examples:
        for a, _ in examples:
            cnt.update(np.asarray(a, dtype=int).flatten().tolist())
    bgc = cnt.most_common(1)[0][0]

    # The single object = bbox of all non-background cells; its height is the period.
    pts = np.argwhere(I != bgc)
    r0, c0 = (int(v) for v in pts.min(0))
    r1, c1 = (int(v) for v in pts.max(0))
    oh, ow = r1 - r0 + 1, c1 - c0 + 1

    G = I.copy()  # simulated working grid (to keep every op visibly effective)
    ops, sels = [], []

    def paste_effect(src_r, n_rows, dst_r):
        blk = I[src_r:src_r + n_rows, c0:c1 + 1]
        reg = G[dst_r:dst_r + n_rows, c0:c1 + 1]
        new = np.where(blk != 0, blk, reg)  # Paste is transparent for 0
        if np.array_equal(new, reg):
            return False
        G[dst_r:dst_r + n_rows, c0:c1 + 1] = new
        return True

    # Copy slots stacked above and below the object with period oh.
    # Slots that run past the top or bottom edge only take the rows that fit.
    full, partial = [], []
    k = 1
    while r0 - k * oh > -oh:
        s = r0 - k * oh
        if s >= 0:
            full.append((r0, oh, s))
        else:
            partial.append((r0 - s, oh + s, 0))      # bottom rows of the object at row 0
        k += 1
    k = 1
    while r0 + k * oh < hi:
        s = r0 + k * oh
        if s + oh <= hi:
            full.append((r0, oh, s))
        else:
            partial.append((r0, hi - s, s))          # top rows of the object
        k += 1
    full.sort(key=lambda t: t[2])

    targets = []
    copied = None
    for (sr, n, dr) in full + partial:
        if copied != (sr, n):
            # CopyI: the object's bbox rows (whole rectangle intended)
            ops.append(28); sels.append([sr, c0, n - 1, ow - 1])
            copied = (sr, n)
        if paste_effect(sr, n, dr):
            ops.append(30); sels.append([dr, c0, 0, 0])
        elif ops and ops[-1] == 28:
            ops.pop(); sels.pop(); copied = None
        targets.append((sr, n, dr))

    # Object cells of colour 0 are transparent to Copy/Paste, so paint them directly.
    if bgc != 0:
        for (sr, n, dr) in targets:
            for i in range(n):
                for j in range(ow):
                    if I[sr + i, c0 + j] == 0 and G[dr + i, c0 + j] != 0:
                        ops.append(0); sels.append([dr + i, c0 + j, 0, 0])
                        G[dr + i, c0 + j] = 0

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
                        f"num_examples+1 ({num_examples + 1}) for task 8eb1be9a"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 8eb1be9a"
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
                                f"for task 8eb1be9a"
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
                    f"Failed to build a complete episode for task 8eb1be9a "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"8eb1be9a-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
