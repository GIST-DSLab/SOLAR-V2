"""
ARC Task: e8dc4411 (RE-ARC) — LLM-generated grid_maker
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
    if b <= a:
        return a
    d = random.uniform(diff_lb, diff_ub)
    return max(a, min(b, a + int(round((b - a) * d))))


def sample_colors(num_examples=None) -> dict:
    bgc, objc, remc = random.sample(range(10), 3)
    return {"bgc": bgc, "objc": objc, "remc": remc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=0, objc=1, remc=2) -> dict:
    max_h = max(9, min(30, max_h))
    max_w = max(9, min(30, max_w))
    h = _unifint(diff_lb, diff_ub, (9, max_h))
    w = _unifint(diff_lb, diff_ub, (9, max_w))
    d = _unifint(diff_lb, diff_ub, (3, min(h, w) // 2 - 1))
    c = np.full((d, d), bgc, dtype=int)
    inds = [(i, j) for i in range(d) for j in range(d) if i >= d // 2 and j >= d // 2]
    ncd = _unifint(diff_lb, diff_ub, (1, len(inds) // 2))
    nc = random.choice((ncd, len(inds) - ncd))
    nc = min(max(2, nc), len(inds) - 1)
    cells = set(random.sample(inds, nc))
    cells |= {random.choice(((d // 2, d // 2), (d // 2, d // 2 - 1)))}
    cells |= {(j, i) for i, j in cells}
    for _ in range(4):
        for (i, j) in cells:
            c[i, j] = objc
        c = np.rot90(c)
    while c.shape[0] > 3:
        border = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
        if set(border.tolist()) != {bgc}:
            break
        c = c[1:-1, 1:-1]
    obj = [(int(i), int(j)) for i, j in zip(*np.where(c == objc))]
    od = max(i for i, _ in obj) - min(i for i, _ in obj) + 1
    loci = random.randint(1, h - 2 * od)
    locj = random.randint(1, w - 2 * od)
    obj = {(i + loci, j + locj) for i, j in obj}
    r0 = min(i for i, _ in obj); r1 = max(i for i, _ in obj)
    c0 = min(j for _, j in obj); c1 = max(j for _, j in obj)
    p = 0
    while any(r0 <= i + p <= r1 and c0 <= j + p <= c1 for i, j in obj):
        p += 1
    obj2 = {(i + p, j + p) for i, j in obj}

    def nb(s):
        return {(i + a, j + b) for i, j in s for a in (-1, 0, 1) for b in (-1, 0, 1)
                if (a, b) != (0, 0)}
    nbhs = nb(obj)
    while not (obj2 & nbhs):
        nbhs = nb(nbhs)
    indic = obj2 & nbhs
    gi = np.full((h, w), bgc, dtype=int)
    for i, j in obj:
        gi[i, j] = objc
    for i, j in indic:
        gi[i, j] = remc
    go = gi.copy()
    k = 1
    while True:
        sh = [(i + p * k, j + p * k) for i, j in obj]
        sh = [(i, j) for i, j in sh if 0 <= i < h and 0 <= j < w]
        if not sh:
            break
        for i, j in sh:
            go[i, j] = remc
        k += 1
    rk = random.randint(0, 3)
    gi = np.rot90(gi, rk)
    go = np.rot90(go, rk)
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    cnt = Counter(I.flatten().tolist())
    bgc = cnt.most_common(1)[0][0]
    fg = [col for col in cnt if col != bgc]
    # marker colour = the colour that grows from input to output in the demonstrations
    remc = None
    if examples:
        votes = Counter()
        for ei, eo in examples:
            ei = np.asarray(ei, dtype=int); eo = np.asarray(eo, dtype=int)
            ci = Counter(ei.flatten().tolist()); co = Counter(eo.flatten().tolist())
            for col in co:
                if co[col] > ci.get(col, 0):
                    votes[col] += 1
        for col, _ in votes.most_common():
            if col in fg:
                remc = col
                break
    if remc is None:
        remc = min(fg, key=lambda col: cnt[col])
    objc = [col for col in fg if col != remc][0]
    obj = [(int(i), int(j)) for i, j in zip(*np.where(I == objc))]
    marker = {(int(i), int(j)) for i, j in zip(*np.where(I == remc))}
    r0 = min(i for i, _ in obj); r1 = max(i for i, _ in obj)
    c0 = min(j for _, j in obj); c1 = max(j for _, j in obj)

    # diagonal direction whose first (bbox-clearing) copy contains the marker
    best = None
    for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        p = 1
        while any(r0 <= i + p * dr <= r1 and c0 <= j + p * dc <= c1 for i, j in obj):
            p += 1
        score = len(marker & {(i + p * dr, j + p * dc) for i, j in obj})
        if best is None or score > best[0]:
            best = (score, dr * p, dc * p)
    _, sr, sc = best

    G = I.copy()
    ops, sels = [], []
    k = 1
    while True:
        copy = [(i + sr * k, j + sc * k) for i, j in obj]
        copy = [(i, j) for i, j in copy if 0 <= i < hi and 0 <= j < wi]
        if not copy:
            break
        rows = {}
        for i, j in copy:
            rows.setdefault(i, []).append(j)
        # paint this copy (shape of the object) row-run by row-run; each run is a full rectangle
        for i in sorted(rows):
            cols = sorted(rows[i])
            runs = []
            s = prev = cols[0]
            for j in cols[1:]:
                if j == prev + 1:
                    prev = j
                    continue
                runs.append((s, prev)); s = prev = j
            runs.append((s, prev))
            for a, b in runs:
                if np.all(G[i, a:b + 1] == remc):
                    continue
                ops.append(remc); sels.append([i, a, 0, b - a])
                G[i, a:b + 1] = remc
        k += 1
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
                        f"num_examples+1 ({num_examples + 1}) for task e8dc4411"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task e8dc4411"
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
                                f"for task e8dc4411"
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
                    f"Failed to build a complete episode for task e8dc4411 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"e8dc4411-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
