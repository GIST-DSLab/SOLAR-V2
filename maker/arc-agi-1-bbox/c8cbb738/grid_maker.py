"""
ARC Task: c8cbb738 (RE-ARC) — LLM-generated grid_maker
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


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    d = random.uniform(diff_lb, diff_ub)
    return min(max(a, round(a + (b - a) * d)), b)


def _analyze(I):
    I = np.asarray(I, dtype=int)
    h, w = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    parts = {}
    for r in range(h):
        for c in range(w):
            v = int(I[r, c])
            if v != bgc:
                parts.setdefault(v, []).append((r, c))
    dims = {}
    for col, cells in parts.items():
        rs = [r for r, _ in cells]
        cs = [c for _, c in cells]
        dims[col] = (min(rs), min(cs), max(rs) - min(rs) + 1, max(cs) - min(cs) + 1)
    gh = max(d[2] for d in dims.values())
    gw = max(d[3] for d in dims.values())
    corner_col = None
    for col, cells in parts.items():
        r0, c0, hh, ww = dims[col]
        if (hh, ww) == (gh, gw) and set(cells) == {(r0, c0), (r0, c0 + ww - 1),
                                                   (r0 + hh - 1, c0), (r0 + hh - 1, c0 + ww - 1)}:
            corner_col = col
    canvas = frozenset((i, j) for i in range(gh) for j in range(gw))
    box = {(i, j) for (i, j) in canvas if i in (0, gh - 1) or j in (0, gw - 1)}
    cen = (gh // 2, gw // 2)
    mult = 2 * max(gh, gw)
    dests = {}
    for col, cells in parts.items():
        r0, c0, oh, ow = dims[col]
        norm = [(r - r0, c - c0) for r, c in cells]

        def score(ij, norm=norm, oh=oh, ow=ow):
            i, j = ij
            sh = {(a + i, b + j) for a, b in norm}
            ctr = (i + oh // 2, j + ow // 2)
            return mult * len(sh & box) - (abs(ctr[0] - cen[0]) + abs(ctr[1] - cen[1]))
        i, j = max(canvas, key=score)
        dests[col] = sorted((a + i, b + j) for a, b in norm)
    return bgc, parts, dims, gh, gw, corner_col, dests


def _solve(I):
    bgc, parts, dims, gh, gw, cc, dests = _analyze(I)
    O = np.full((gh, gw), bgc, dtype=int)
    for col, cells in dests.items():
        for r, c in cells:
            if 0 <= r < gh and 0 <= c < gw:
                O[r, c] = col
    return O


def sample_colors(num_examples=None) -> dict:
    return {"bgc": random.choice(range(10))}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, **kwargs) -> dict:
    if bgc is None:
        bgc = random.choice(range(10))
    max_h = min(max_h, 30)
    max_w = min(max_w, 30)
    for _ in range(200):
        gh = _unifint(diff_lb, diff_ub, (3, max(3, min(10, max_h // 2))))
        gw = _unifint(diff_lb, diff_ub, (3, max(3, min(10, max_w // 2))))
        h = _unifint(diff_lb, diff_ub, (min(gh * 2, max_h), max_h))
        w = _unifint(diff_lb, diff_ub, (min(gw * 2, max_w), max_w))
        remcols = [c for c in range(10) if c != bgc]
        ncols = _unifint(diff_lb, diff_ub, (1, 9))
        ccols = random.sample(remcols, ncols)
        gi = np.full((h, w), bgc, dtype=int)
        go = np.full((gh, gw), bgc, dtype=int)
        ring = {(i, j) for i in range(gh) for j in range(gw) if i in (0, gh - 1) or j in (0, gw - 1)}
        crns = {(0, 0), (0, gw - 1), (gh - 1, 0), (gh - 1, gw - 1)}
        remring = ring - crns
        nrr = len(remring)
        sc = ccols[0]
        for (i, j) in crns:
            go[i, j] = sc
        loci = random.randint(0, h - gh)
        locj = random.randint(0, w - gw)
        for (i, j) in crns:
            gi[i + loci, j + locj] = sc
        ccols = ccols[1:]
        bL = {(i, 0) for i in range(gh)}
        bR = {(i, gw - 1) for i in range(gh)}
        bT = {(0, j) for j in range(gw)}
        bB = {(gh - 1, j) for j in range(gw)}
        validpairs = [(bL, bT), (bL, bB), (bR, bT), (bR, bB)]
        for c in ccols:
            if len(remring) < 3:
                break
            k = _unifint(diff_lb, diff_ub, (3, max(3, min(len(remring), nrr // len(ccols)))))
            k = min(k, len(remring))
            obj = set(random.sample(sorted(remring), k))
            if not any(obj & b1 and obj & b2 for b1, b2 in validpairs):
                continue
            mr = min(i for i, _ in obj)
            mc = min(j for _, j in obj)
            objn = [(i - mr, j - mc) for i, j in obj]
            oh = max(i for i, _ in objn) + 1
            ow = max(j for _, j in objn) + 1
            cands = [(i, j) for i in range(h - oh + 1) for j in range(w - ow + 1)
                     if all(gi[i + a, j + b] == bgc for a, b in objn)]
            if not cands:
                continue
            li, lj = random.choice(cands)
            for a, b in objn:
                gi[li + a, lj + b] = c
            for i, j in obj:
                go[i, j] = c
            remring -= obj
        if not np.array_equal(_solve(gi), go):
            continue
        return {"input": gi.tolist(), "output": go.tolist()}
    raise RuntimeError("generation failed")


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    bgc, parts, dims, gh, gw, cc, dests = _analyze(I)
    r0, c0, _, _ = dims[cc]
    ops, sels = [], []
    # Crop the canvas to the full rectangle framed by the four corner markers.
    ops.append(33); sels.append([r0, c0, gh - 1, gw - 1])
    G = I[r0:r0 + gh, c0:c0 + gw].copy()
    # Clear everything in the frame except the four corner markers (interior + 4 edge strips),
    # only where a strip currently holds something other than background.
    regions = [(1, 1, gh - 2, gw - 2), (0, 1, 1, gw - 2), (gh - 1, 1, 1, gw - 2),
               (1, 0, gh - 2, 1), (1, gw - 1, gh - 2, 1)]
    for (r, c, hh, ww) in regions:
        if hh <= 0 or ww <= 0:
            continue
        if np.any(G[r:r + hh, c:c + ww] != bgc):
            ops.append(bgc); sels.append([r, c, hh - 1, ww - 1])
            G[r:r + hh, c:c + ww] = bgc
    # Place each object (one per colour) into its slot on the frame ring, run by run.
    for col in sorted(dests):
        if col == cc:
            continue
        cells = set(p for p in dests[col] if 0 <= p[0] < gh and 0 <= p[1] < gw)
        done = set()
        for (r, c) in sorted(cells):
            if (r, c) in done:
                continue
            run = [(r, c)]
            while (r, run[-1][1] + 1) in cells and (r, run[-1][1] + 1) not in done:
                run.append((r, run[-1][1] + 1))
            if len(run) == 1:
                while (run[-1][0] + 1, c) in cells and (run[-1][0] + 1, c) not in done:
                    run.append((run[-1][0] + 1, c))
            rr = [p[0] for p in run]
            cs = [p[1] for p in run]
            if all(G[p] == col for p in run):
                done.update(run)
                continue
            ops.append(col)
            sels.append([min(rr), min(cs), max(rr) - min(rr), max(cs) - min(cs)])
            for p in run:
                G[p] = col
            done.update(run)
    ops.append(34); sels.append([0, 0, gh - 1, gw - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task c8cbb738"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task c8cbb738"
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
                                f"for task c8cbb738"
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
                    f"Failed to build a complete episode for task c8cbb738 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"c8cbb738-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
