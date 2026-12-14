"""
ARC Task: bda2d7a6 (RE-ARC) — LLM-generated grid_maker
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

VARIANTS = [{"wrap_same": False}, {"wrap_same": True}]


def sample_colors(num_examples=None) -> dict:
    ncols = random.randint(2, 10)
    cols = random.sample(range(10), ncols)
    n_ex = num_examples if num_examples else 3
    if n_ex >= len(VARIANTS):
        ex = [dict(v) for v in VARIANTS]
        ex += [dict(random.choice(VARIANTS)) for _ in range(n_ex - len(VARIANTS))]
        random.shuffle(ex)
    else:
        ex = [dict(v) for v in random.sample(VARIANTS, n_ex)]
    plan = ex + [dict(random.choice(ex))]
    return {"cols": cols, "instance_plan": plan}


def _box(g, c, r0, c0, r1, c1):
    g[r0, c0:c1 + 1] = c
    g[r1, c0:c1 + 1] = c
    g[r0:r1 + 1, c0] = c
    g[r0:r1 + 1, c1] = c


def _comps(I):
    H, W = I.shape
    seen = np.zeros((H, W), bool)
    out = []
    for r in range(H):
        for c in range(W):
            if seen[r, c]:
                continue
            col = I[r, c]
            st = [(r, c)]
            seen[r, c] = True
            cells = []
            while st:
                a, b = st.pop()
                cells.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < H and 0 <= y < W and not seen[x, y] and I[x, y] == col:
                        seen[x, y] = True
                        st.append((x, y))
            out.append((int(col), cells))
    return out


def _transform(I):
    I = np.asarray(I, dtype=int)
    objs = _comps(I)

    def md(o):
        rs = [p[0] for p in o[1]]
        cs = [p[1] for p in o[1]]
        return max(max(rs) - min(rs) + 1, max(cs) - min(cs) + 1)

    objs.sort(key=md)
    O = I.copy()
    seq = list(objs)
    if seq[0][0] == seq[-1][0]:
        seq = [(seq[0][0], seq[0][1] + seq[-1][1])] + seq[1:-1]
    cols = [o[0] for o in seq]
    tgt = [seq[-1]] + seq[:-1]
    for c, o in zip(cols, tgt):
        for p in o[1]:
            O[p] = c
    return O


def generate(diff_lb, diff_ub, max_h=30, max_w=30, cols=None, wrap_same=None) -> dict:
    if cols is None:
        cols = random.sample(range(10), random.randint(2, 10))
    if wrap_same is None:
        wrap_same = random.choice([False, True])
    hmax = max(2, min(14, max_h // 2))
    wmax = max(2, min(14, max_w // 2))
    while True:
        h = random.randint(2, hmax)
        w = random.randint(2, wmax)
        n = min(h, w)
        if wrap_same and n < 3:
            continue
        colord = [random.choice(cols) for _ in range(n)]
        if wrap_same:
            colord[-1] = colord[0]
            if all(c == colord[0] for c in colord):
                continue
        else:
            if colord[0] == colord[-1]:
                continue
        break
    gi = np.zeros((2 * h, 2 * w), dtype=int)
    for idx, ci in enumerate(colord):
        _box(gi, ci, idx, idx, 2 * h - 1 - idx, 2 * w - 1 - idx)
    go = _transform(gi)
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    objs = _comps(I)

    def bb(o):
        rs = [p[0] for p in o[1]]
        cs = [p[1] for p in o[1]]
        return min(rs), min(cs), max(rs), max(cs)

    def md(o):
        r0, c0, r1, c1 = bb(o)
        return max(r1 - r0 + 1, c1 - c0 + 1)

    order = sorted(range(len(objs)), key=lambda i: md(objs[i]))
    # Rule: each concentric band takes the colour of the next band outward;
    # the outermost band takes the innermost colour (innermost+outermost
    # are merged into one object when they share a colour).
    seq = [[i] for i in order]
    if len(order) > 1 and objs[order[0]][0] == objs[order[-1]][0]:
        seq = [[order[0], order[-1]]] + seq[1:-1]
    cols = [objs[g[0]][0] for g in seq]
    tgt = [seq[-1]] + seq[:-1]
    newc = {}
    for c, g in zip(cols, tgt):
        for i in g:
            newc[i] = c

    ops, sels = [], []
    G = I.copy()
    # Layering: paint each band's full bounding rectangle (the band plus
    # everything nested inside it) with the band's new colour, outermost
    # first; inner bands are then drawn on top.
    for i in reversed(order):
        r0, c0, r1, c1 = bb(objs[i])
        c = newc[i]
        if np.all(G[r0:r1 + 1, c0:c1 + 1] == c):
            continue
        ops.append(c)
        sels.append([r0, c0, r1 - r0, c1 - c0])
        G[r0:r1 + 1, c0:c1 + 1] = c

    ops.append(34)
    sels.append([0, 0, hi - 1, wi - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task bda2d7a6"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task bda2d7a6"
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
                                f"for task bda2d7a6"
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
                    f"Failed to build a complete episode for task bda2d7a6 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"bda2d7a6-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
