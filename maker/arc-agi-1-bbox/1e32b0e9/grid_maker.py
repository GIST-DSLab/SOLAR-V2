"""
ARC Task: 1e32b0e9 (RE-ARC) — LLM-generated grid_maker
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
from maker.sel_helpers import sel_of  # not used: bbox-only selections


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc, linc, fgc = random.sample(cols, 3)
    return {"bgc": bgc, "linc": linc, "fgc": fgc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, linc=None, fgc=None, **kwargs) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        d = random.uniform(lb, ub)
        return max(a, min(b, int(round(a + (b - a) * d))))

    if bgc is None or linc is None or fgc is None:
        bgc, linc, fgc = random.sample(range(10), 3)
    for _ in range(200):
        h = unifint(diff_lb, diff_ub, (4, 6))
        w = unifint(diff_lb, diff_ub, (4, 6))
        nh = unifint(diff_lb, diff_ub, (1, 4))
        nw = unifint(diff_lb, diff_ub, (1 if nh > 1 else 2, 3))
        fullh = h * nh + (nh - 1)
        fullw = w * nw + (nw - 1)
        if fullh <= max_h and fullw <= max_w:
            break
    gi = [[linc] * fullw for _ in range(fullh)]
    llocs = [(a, b) for a in range(0, fullh, h + 1) for b in range(0, fullw, w + 1)]
    srcloc = random.choice(llocs)
    remlocs = [l for l in llocs if l != srcloc]
    ncells = unifint(diff_lb, diff_ub, (0, (h - 2) * (w - 2) - 1))
    inds = {(i, j) for i in range(h - 2) for j in range(w - 2)}
    sp = random.choice(sorted(inds))
    shp = {sp}
    for _ in range(ncells):
        nb = set()
        for (i, j) in shp:
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb.add((i + di, j + dj))
        cand = sorted((inds - shp) & nb)
        shp.add(random.choice(cand))
    shp = {(i + 1, j + 1) for i, j in shp}

    def paint_cell(g, loc, cellmap):
        a, b = loc
        for i in range(h):
            for j in range(w):
                g[a + i][b + j] = cellmap.get((i, j), bgc)

    paint_cell(gi, srcloc, {p: fgc for p in shp})
    go = [row[:] for row in gi]
    ncc = ncells + 1
    for rl in remlocs:
        nleft = random.randint(0, ncc)
        subobj = random.sample(sorted(shp), nleft)
        paint_cell(gi, rl, {p: fgc for p in subobj})
        m = {p: linc for p in shp}
        for p in subobj:
            m[p] = fgc
        paint_cell(go, rl, m)
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    import numpy as np
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    H, W = I.shape
    bgc = int(I[0, 0])  # cell corners are always background
    # line color: a fully uniform row/column whose colour isn't bgc
    linc = None
    sep_rows = [r for r in range(H) if len(set(I[r].tolist())) == 1 and I[r, 0] != bgc]
    sep_cols = [c for c in range(W) if len(set(I[:, c].tolist())) == 1 and I[0, c] != bgc]
    if sep_rows:
        linc = int(I[sep_rows[0], 0])
    elif sep_cols:
        linc = int(I[0, sep_cols[0]])
    h = sep_rows[0] if sep_rows else H
    w = sep_cols[0] if sep_cols else W
    others = [c for c in set(I.flatten().tolist()) if c not in (bgc, linc)]
    ops, sels = [], []
    if others:
        fgc = others[0]
        locs = [(a, b) for a in range(0, H, h + 1) for b in range(0, W, w + 1)]
        def cellset(loc):
            a, b = loc
            return {(i, j) for i in range(h) for j in range(w) if I[a + i, b + j] == fgc}
        sets = {l: cellset(l) for l in locs}
        src = max(locs, key=lambda l: len(sets[l]))
        shape = sets[src]
        for loc in locs:
            if loc == src:
                continue
            a, b = loc
            missing = shape - sets[loc]
            # paint missing shape cells in linc, grouped into horizontal runs
            for i in sorted({p[0] for p in missing}):
                js = sorted(j for (ii, j) in missing if ii == i)
                start = prev = js[0]
                for j in js[1:] + [None]:
                    if j is not None and j == prev + 1:
                        prev = j
                        continue
                    ops.append(linc)
                    sels.append([a + i, b + start, 0, prev - start])
                    if j is not None:
                        start = prev = j
    ops.append(34)
    sels.append([0, 0, H - 1, W - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 1e32b0e9"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 1e32b0e9"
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
                                f"for task 1e32b0e9"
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
                    f"Failed to build a complete episode for task 1e32b0e9 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"1e32b0e9-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
