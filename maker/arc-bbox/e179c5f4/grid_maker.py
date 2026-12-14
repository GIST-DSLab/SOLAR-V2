"""
ARC Task: e179c5f4 (RE-ARC) — LLM-generated grid_maker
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


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    if b <= a:
        return a
    d = random.uniform(diff_lb, diff_ub)
    return int(round(a + (b - a) * d))


def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 8]
    bgc, linc = random.sample(cols, 2)
    return {"bgc": bgc, "linc": linc}


def _tf(g, name):
    g = np.asarray(g)
    if name == "identity":
        return g
    if name == "dmirror":
        return g.T
    if name == "cmirror":
        return np.rot90(g, 2).T
    if name == "vmirror":
        return g[:, ::-1]
    if name == "hmirror":
        return g[::-1, :]
    if name == "rot90":
        return np.rot90(g, 3)
    if name == "rot180":
        return np.rot90(g, 2)
    if name == "rot270":
        return np.rot90(g, 1)


def generate(diff_lb, diff_ub, max_h, max_w, bgc=0, linc=1) -> dict:
    lim = max(max_h, max_w)
    for _ in range(200):
        w = _unifint(diff_lb, diff_ub, (2, min(10, lim - 1)))
        h = _unifint(diff_lb, diff_ub, (w + 1, lim))
        gi = np.full((h, w), bgc, dtype=int)
        gi[h - 1, 0] = linc
        go = gi.copy()
        r, c, direc = h - 1, 0, 1
        while True:
            r, c = r - 1, c + direc
            if c == w - 1 or c == 0:
                direc *= -1
            if r < 0:
                break
            go[r, c] = linc
        mfs = ["identity", "dmirror", "cmirror", "vmirror", "hmirror", "rot90", "rot180", "rot270"]
        for fn in random.sample(mfs, random.choice((1, 2))):
            gi = _tf(gi, fn)
            go = _tf(go, fn)
        gix, gox = gi.copy(), go.copy()
        gi, go = gi.copy(), go.copy()
        numlins = _unifint(diff_lb, diff_ub, (1, 4))
        mirrors = []
        if numlins > 1:
            mirrors.append(lambda g: g[::-1, :])
        if numlins > 2:
            mirrors.append(lambda g: g[:, ::-1])
        if numlins > 3:
            mirrors.append(lambda g: g[::-1, ::-1])
        for m in mirrors:
            gi[m(gix) == linc] = linc
            go[m(gox) == linc] = linc
        go[go == bgc] = 8
        if gi.shape[0] <= max_h and gi.shape[1] <= max_w:
            return {"input": gi.tolist(), "output": go.tolist()}
    raise ValueError("could not fit grid")


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    corners = {(0, 0), (0, wi - 1), (hi - 1, 0), (hi - 1, wi - 1)}
    inner = [int(I[r, c]) for r in range(hi) for c in range(wi) if (r, c) not in corners]
    bgc = max(set(inner), key=inner.count)
    seeds = sorted(p for p in corners if I[p] != bgc)
    linc = int(I[seeds[0]])

    portrait = hi > wi
    L, S = (hi, wi) if portrait else (wi, hi)  # long / short extents

    ops, sels = [], []
    grid = I.copy()
    # draw the bouncing diagonal line from each seed corner, walking along the long axis
    for (r0, c0) in seeds:
        a0, b0 = (r0, c0) if portrait else (c0, r0)  # a = long coord, b = short coord
        da = 1 if a0 == 0 else -1
        db = 1 if b0 == 0 else -1
        a, b = a0, b0
        while True:
            a, b = a + da, b + db
            if b == S - 1 or b == 0:
                db = -db
            if not (0 <= a < L):
                break
            r, c = (a, b) if portrait else (b, a)
            if grid[r, c] != linc:
                ops.append(linc); sels.append([r, c, 0, 0])
                grid[r, c] = linc
    # recolor every remaining background region (4-connected, split by the lines) to 8
    for r in range(hi):
        for c in range(wi):
            if grid[r, c] == bgc:
                ops.append(18); sels.append([r, c, 0, 0])
                stack = [(r, c)]
                grid[r, c] = 8
                while stack:
                    x, y = stack.pop()
                    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if 0 <= nx < hi and 0 <= ny < wi and grid[nx, ny] == bgc:
                            grid[nx, ny] = 8
                            stack.append((nx, ny))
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
                        f"num_examples+1 ({num_examples + 1}) for task e179c5f4"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task e179c5f4"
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
                                f"for task e179c5f4"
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
                    f"Failed to build a complete episode for task e179c5f4 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"e179c5f4-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
