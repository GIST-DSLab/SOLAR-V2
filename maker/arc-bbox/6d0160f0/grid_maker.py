"""
ARC Task: 6d0160f0 (RE-ARC) — LLM-generated grid_maker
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
from collections import Counter
import numpy as np


def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 4]
    bgc, linc = random.sample(cols, 2)
    return {"bgc": bgc, "linc": linc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, linc=None) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b <= a:
            return a
        lo = a + round((b - a) * lb)
        hi = a + round((b - a) * ub)
        lo = max(a, min(b, lo))
        hi = max(lo, min(b, hi))
        return random.randint(lo, hi)

    cols = [c for c in range(10) if c != 4]
    if bgc is None or linc is None:
        bgc, linc = random.sample(cols, 2)

    def maxdim(m):
        k = 2
        while k < 5 and (k + 1) * (k + 1) + (k + 1) - 1 <= m:
            k += 1
        return k

    h = unifint(diff_lb, diff_ub, (2, maxdim(max_h)))
    w = unifint(diff_lb, diff_ub, (2, maxdim(max_w)))
    fullh = h * h + h - 1
    fullw = w * w + w - 1
    gi = [[bgc] * fullw for _ in range(fullh)]
    for i in range(h, fullh, h + 1):
        for j in range(fullw):
            gi[i][j] = linc
    for j in range(w, fullw, w + 1):
        for i in range(fullh):
            gi[i][j] = linc
    go = [row[:] for row in gi]
    dense = [(a, b) for a in range(h) for b in range(w)]
    sparse = [(a * (h + 1), b * (w + 1)) for a, b in dense]
    noccs = unifint(diff_lb, diff_ub, (1, h * w))
    locs = random.sample(sparse, noccs)
    trgtl = random.choice(locs)
    remlocs = [l for l in locs if l != trgtl]
    ntrgt = unifint(diff_lb, diff_ub, (1, h * w - 1))
    place = random.choice(dense)
    ncols = unifint(diff_lb, diff_ub, (1, 9))
    ccols = random.sample(cols, ncols)
    cands = [d for d in dense if d != place]
    trgrem = random.sample(cands, ntrgt)
    trgtobj = [(4, place)] + [(random.choice(ccols), ij) for ij in trgrem]
    off = (place[0] * (h + 1), place[1] * (w + 1))
    for v, (a, b) in trgtobj:
        if v != linc:
            go[a + off[0]][b + off[1]] = v
    for v, (a, b) in trgtobj:
        gi[a + trgtl[0]][b + trgtl[1]] = v
    for rl in remlocs:
        tlo = random.choice(ccols)
        ncells = unifint(diff_lb, diff_ub, (1, h * w - 1))
        inds = random.sample(dense, ncells)
        pool = [c for c in ccols if c != tlo] if len(ccols) > 1 else ccols
        for (a, b) in inds:
            gi[a + rl[0]][b + rl[1]] = random.choice(pool)
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape

    # grid is h blocks of size h (plus h-1 separator lines): H = h*h + h - 1
    def blk(n):
        k = 2
        while k * k + k - 1 < n:
            k += 1
        return k

    h, w = blk(H), blk(W)
    linc = int(I[h, 0])  # first separator row

    # background: dominant non-line colour of the demonstration outputs
    cnt = Counter()
    if examples:
        for _, eo in examples:
            cnt.update(int(v) for v in np.asarray(eo).flatten().tolist())
    else:
        cnt.update(int(v) for v in I.flatten().tolist())
    cnt.pop(linc, None)
    bgc = cnt.most_common(1)[0][0]

    G = I.copy()
    ops, sels = [], []

    def color(c, r0, c0, hh, ww):
        ops.append(int(c))
        sels.append([r0, c0, hh - 1, ww - 1])
        G[r0:r0 + hh, c0:c0 + ww] = c

    blocks = [(a * (h + 1), b * (w + 1)) for a in range(h) for b in range(w)]
    src = None
    for (r0, c0) in blocks:
        if (I[r0:r0 + h, c0:c0 + w] == 4).any():
            src = (r0, c0)
    pr, pc = map(int, np.argwhere(I[src[0]:src[0] + h, src[1]:src[1] + w] == 4)[0])
    dst = (pr * (h + 1), pc * (w + 1))
    sr, sc = src
    dr, dc = dst

    # 1. clear every other occupied block (incl. destination) — whole block rectangle
    for (r0, c0) in blocks:
        if (r0, c0) == src:
            continue
        if (G[r0:r0 + h, c0:c0 + w] != bgc).any():
            color(bgc, r0, c0, h, w)

    if src != dst:
        # 2. copy the 4-block from input, paste it into the block the 4 points to
        ops.append(28); sels.append([sr, sc, h - 1, w - 1])  # full block rectangle
        ops.append(30); sels.append([dr, dc, 0, 0])
        for a in range(h):
            for b in range(w):
                v = I[sr + a, sc + b]
                if v != 0:
                    G[dr + a, dc + b] = v
        # 3. colour-0 content cells are not carried by Paste
        for a in range(h):
            for b in range(w):
                if I[sr + a, sc + b] == 0 and linc != 0 and G[dr + a, dc + b] != 0:
                    color(0, dr + a, dc + b, 1, 1)

    # 4. cells of the line colour in the target vanish into background
    for a in range(h):
        for b in range(w):
            if I[sr + a, sc + b] == linc and G[dr + a, dc + b] != bgc:
                color(bgc, dr + a, dc + b, 1, 1)

    # 5. clear the original source block
    if src != dst and (G[sr:sr + h, sc:sc + w] != bgc).any():
        color(bgc, sr, sc, h, w)

    ops.append(34); sels.append([0, 0, H - 1, W - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 6d0160f0"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 6d0160f0"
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
                                f"for task 6d0160f0"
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
                    f"Failed to build a complete episode for task 6d0160f0 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"6d0160f0-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
