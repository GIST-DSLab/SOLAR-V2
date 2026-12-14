"""
ARC Task: 73251a56 (RE-ARC) — LLM-generated grid_maker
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
    return {"noisec": random.choice(range(10))}


def generate(diff_lb, diff_ub, max_h, max_w, noisec=None, **kw):
    from dsl import (interval, remove, canvas, asindices, sfilter, fill, connect,
                     asobject, dmirror, paint, palette, toobject, ofcolor, backdrop,
                     identity, rot90, rot180, rot270)
    from utils import unifint
    from random import choice, sample, randint
    cols = interval(0, 10, 1)
    if noisec is None:
        noisec = choice(cols)
    remcols = remove(noisec, cols)
    dmax = max(10, min(30, max_h, max_w))
    while True:
        d = unifint(diff_lb, diff_ub, (10, dmax))
        h, w = d, d
        nsl = unifint(diff_lb, diff_ub, (2, min(9, h // 2)))
        slopes = [0] + sorted(sample(interval(1, h - 1, 1), nsl - 1))
        ccols = sample(remcols, nsl)
        gi = canvas(-1, (h, w))
        inds = asindices(gi)
        for col, hdelt in zip(ccols, slopes):
            slope = hdelt / w
            locs = sfilter(inds, lambda ij: slope * ij[1] <= ij[0])
            gi = fill(gi, col, locs)
        ln = connect((0, 0), (d - 1, d - 1))
        gi = fill(gi, ccols[-2], ln)
        obj = asobject(gi)
        obj = sfilter(obj, lambda cij: cij[1][1] >= cij[1][0])
        gi = paint(gi, dmirror(obj))
        cf1 = lambda g: ccols[-2] in palette(toobject(ln, g))
        cf2 = lambda g: len((ofcolor(g, noisec) & frozenset({ij[::-1] for ij in ofcolor(g, noisec)})) - ln) == 0
        ndist = unifint(diff_lb, diff_ub, (1, (h * w) // 15))
        tr = 0
        succ = 0
        maxtr = 10 * ndist
        go = tuple(e for e in gi)
        while tr < maxtr and succ < ndist:
            tr += 1
            oh = randint(1, 5)
            ow = randint(1, 5)
            loci = randint(1, h - oh - 1)
            locj = randint(1, w - ow - 1)
            bd = backdrop(frozenset({(loci, locj), (loci + oh - 1, locj + ow - 1)}))
            gi2 = fill(gi, noisec, bd)
            if cf1(gi2) and cf2(gi2):
                succ += 1
                gi = gi2
        if gi != go:
            break
    rotf = choice((identity, rot90, rot180, rot270))
    gi = rotf(gi)
    go = rotf(go)
    return {"input": gi, "output": go}


def _mirror(r, c, n, axis):
    return (c, r) if axis == 0 else (n - 1 - c, n - 1 - r)


def _on_axis(r, c, n, axis):
    return r == c if axis == 0 else r + c == n - 1


def _valid(I, col, axis):
    n = I.shape[0]
    has = False
    for r in range(n):
        for c in range(n):
            if _on_axis(r, c, n, axis):
                continue
            mr, mc = _mirror(r, c, n, axis)
            a, b = I[r, c], I[mr, mc]
            if a == col:
                has = True
                if b == col:
                    return False
            elif b != col and a != b:
                return False
    return has


def _detect(I, pref=None):
    cands = []
    for axis in (0, 1):
        for col in sorted(set(I.flatten().tolist())):
            if _valid(I, col, axis):
                cands.append((col, axis))
    if pref is not None:
        p = [x for x in cands if x[0] == pref]
        if p:
            return p[0]
    if not cands:
        return None
    return min(cands, key=lambda x: int((I == x[0]).sum()))


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    n = I.shape[0]
    # noise colour convention: the colour present in every demo input but absent from its output
    pref = None
    if examples:
        common = None
        for ei, eo in examples:
            ei = np.asarray(ei)
            eo = np.asarray(eo)
            s = set(ei.flatten().tolist()) - set(eo.flatten().tolist())
            common = s if common is None else (common & s)
        if common and len(common) == 1:
            pref = next(iter(common))
    col, axis = _detect(I, pref)
    # symmetry-axis colour from surviving axis cells
    diag = [int(I[r, c]) for r in range(n) for c in range(n)
            if _on_axis(r, c, n, axis) and I[r, c] != col]
    dcol = Counter(diag).most_common(1)[0][0] if diag else col
    target = {}
    for r in range(n):
        for c in range(n):
            if I[r, c] != col:
                continue
            mr, mc = _mirror(r, c, n, axis)
            t = dcol if _on_axis(r, c, n, axis) else int(I[mr, mc])
            if t != col:
                target[(r, c)] = t
    # repair each noise blob in turn, painting row-runs of identical mirror colour
    seen = set()
    ops, sels = [], []
    for start in sorted(target):
        if start in seen:
            continue
        comp = []
        stack = [start]
        seen.add(start)
        while stack:
            p = stack.pop()
            comp.append(p)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (p[0] + dr, p[1] + dc)
                if q in target and q not in seen:
                    seen.add(q)
                    stack.append(q)
        for r in sorted({p[0] for p in comp}):
            cols_ = sorted(c for (rr, c) in comp if rr == r)
            i = 0
            while i < len(cols_):
                j = i
                while (j + 1 < len(cols_) and cols_[j + 1] == cols_[j] + 1
                       and target[(r, cols_[j + 1])] == target[(r, cols_[i])]):
                    j += 1
                t = target[(r, cols_[i])]
                ops.append(t)
                sels.append([r, cols_[i], 0, cols_[j] - cols_[i]])
                i = j + 1
    ops.append(34)
    sels.append([0, 0, n - 1, n - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 73251a56"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 73251a56"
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
                                f"for task 73251a56"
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
                    f"Failed to build a complete episode for task 73251a56 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"73251a56-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
