"""
ARC Task: c3f564a4 (RE-ARC) — LLM-generated grid_maker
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
    # Only the noise colour (fixc) has a fixed role; pattern colours are a free per-instance choice.
    return {"fixc": random.choice(range(10))}


def generate(diff_lb, diff_ub, max_h, max_w, fixc=None, **kw) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b <= a:
            return a
        lo = a + (b - a) * lb
        hi = a + (b - a) * ub
        return max(a, min(b, int(round(random.uniform(lo, hi)))))

    if fixc is None:
        fixc = random.randrange(10)
    H = max(7, min(30, max_h))
    W = max(7, min(30, max_w))
    h = unifint(diff_lb, diff_ub, (7, H))
    w = unifint(diff_lb, diff_ub, (7, W))
    p = unifint(diff_lb, diff_ub, (2, min(9, min(h // 3, w // 3))))
    ccols = random.sample([c for c in range(10) if c != fixc], p)
    diag = random.choice((True, False))
    go = np.zeros((h, w), dtype=int)
    for i in range(h):
        for j in range(w):
            jj = j + i if diag else j
            go[i, j] = ccols[jj % p]
    gi = go.copy()
    nsq = unifint(diff_lb, diff_ub, (1, max(1, (h * w) // 25)))
    tr = succ = 0
    while succ < nsq and tr < 4 * nsq:
        oh = unifint(diff_lb, diff_ub, (2, 5))
        ow = unifint(diff_lb, diff_ub, (2, 5))
        li = random.randint(0, h - oh)
        lj = random.randint(0, w - ow)
        t = gi.copy()
        t[li:li + oh, lj:lj + ow] = fixc
        clean = t != fixc
        okocc = False
        for i in range(h):
            for j in range(w - p + 1):
                if all(t[i, j + k] == ccols[k] for k in range(p)):
                    okocc = True
                    break
            if okocc:
                break
        if okocc and clean.all(axis=1).any() and clean.all(axis=0).any():
            gi = t
            succ += 1
        tr += 1
    if random.choice((True, False)):
        gi = np.rot90(gi, 3)
        go = np.rot90(go, 3)
    return {"input": [list(map(int, r)) for r in gi],
            "output": [list(map(int, r)) for r in go]}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    h, w = I.shape

    def period(v):
        n = len(v)
        for p in range(1, n):
            if all(v[i] == v[i + p] for i in range(n - p)):
                return p
        return n

    # periods of the clean pattern (as in the verifier): min row period / min column period
    rp = [period(I[r, :]) for r in range(h)]
    cp = [period(I[:, c]) for c in range(w)]
    ph, pv = min(rp), min(cp)
    pat = set()
    for r in range(h):
        if rp[r] == ph:
            pat |= set(I[r, :].tolist())
    for c in range(w):
        if cp[c] == pv:
            pat |= set(I[:, c].tolist())
    others = [c for c in set(I.flatten().tolist()) if c not in pat]
    if not others:
        return [34], [[0, 0, h - 1, w - 1]]
    fixc = others[0]

    # colour each noise cell should have, read from the nearest clean lattice copy in I
    def predict(r, c):
        best = None
        for k in range(-(h // pv) - 1, h // pv + 2):
            for l in range(-(w // ph) - 1, w // ph + 2):
                rr, cc = r + k * pv, c + l * ph
                if 0 <= rr < h and 0 <= cc < w and I[rr, cc] != fixc:
                    d = abs(k) + abs(l)
                    if best is None or d < best[0]:
                        best = (d, int(I[rr, cc]))
        return best[1]

    noise = {(r, c) for r in range(h) for c in range(w) if I[r, c] == fixc}
    pred = {cell: predict(*cell) for cell in noise}

    # connected noise patches (4-conn), handled one at a time
    comps, seen = [], set()
    for cell in sorted(noise):
        if cell in seen:
            continue
        st, comp = [cell], []
        seen.add(cell)
        while st:
            r, c = st.pop()
            comp.append((r, c))
            for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if nb in noise and nb not in seen:
                    seen.add(nb)
                    st.append(nb)
        comps.append(sorted(comp))

    # within a patch, repaint by straight runs of equal pattern colour (rectangles)
    def runs(comp, horiz):
        cs = set(comp)
        out = []
        for (r, c) in comp:
            pr = (r, c - 1) if horiz else (r - 1, c)
            if pr in cs and pred[pr] == pred[(r, c)]:
                continue
            n = 1
            while True:
                nx = (r, c + n) if horiz else (r + n, c)
                if nx in cs and pred[nx] == pred[(r, c)]:
                    n += 1
                else:
                    break
            out.append((pred[(r, c)], [r, c, 0, n - 1] if horiz else [r, c, n - 1, 0]))
        return out

    ops, sels = [], []
    for comp in comps:
        a = runs(comp, True)
        b = runs(comp, False)
        for col, sel in (a if len(a) <= len(b) else b):
            ops.append(col)
            sels.append(sel)
    ops.append(34)
    sels.append([0, 0, h - 1, w - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task c3f564a4"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task c3f564a4"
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
                                f"for task c3f564a4"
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
                    f"Failed to build a complete episode for task c3f564a4 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"c3f564a4-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
