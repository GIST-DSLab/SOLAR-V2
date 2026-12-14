"""
ARC Task: 890034e9 (RE-ARC) — LLM-generated grid_maker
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


def _unifint(lb, ub, rng):
    a, b = rng
    if b < a:
        b = a
    lo = a + (b - a) * lb
    hi = a + (b - a) * ub
    return int(round(random.uniform(lo, hi)))


def _find_marker(I):
    # Marker = a single-colour hollow rectangular frame (min side > 2) whose interior is all 0;
    # among candidate frame colours take the least common one (as the verifier does).
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    seen = np.zeros((H, W), bool)
    cands = []
    for r in range(H):
        for c in range(W):
            if seen[r, c] or I[r, c] == 0:
                continue
            col = I[r, c]
            stack = [(r, c)]
            seen[r, c] = True
            comp = []
            while stack:
                y, x = stack.pop()
                comp.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and not seen[ny, nx] and I[ny, nx] == col:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            rs = [p[0] for p in comp]
            cs = [p[1] for p in comp]
            r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
            bh, bw = r1 - r0 + 1, c1 - c0 + 1
            if min(bh, bw) <= 2:
                continue
            box = {(y, x) for y in range(r0, r1 + 1) for x in range(c0, c1 + 1)
                   if y in (r0, r1) or x in (c0, c1)}
            if set(comp) != box:
                continue
            interior_zero = bool((I[r0 + 1:r1, c0 + 1:c1] == 0).all())
            cands.append((col, r0, c0, bh, bw, interior_zero))
    if not cands:
        return None
    good = [x for x in cands if x[5]] or cands
    cols = [x[0] for x in good]
    best = min(set(cols), key=lambda k: (cols.count(k), k))
    return [x for x in good if x[0] == best][0]


def _occurrences(I, oh, ow):
    H, W = I.shape
    occ = []
    for i in range(H - oh + 1):
        for j in range(W - ow + 1):
            if (I[i:i + oh, j:j + ow] == 0).all():
                occ.append((i, j))
    return occ


def _solve(I):
    I = np.asarray(I, dtype=int)
    m = _find_marker(I)
    if m is None:
        return None
    col, r0, c0, bh, bw, _ = m
    oh, ow = bh - 2, bw - 2
    G = I.copy()
    for (i, j) in _occurrences(I, oh, ow):
        for y in range(i - 1, i + oh + 1):
            for x in range(j - 1, j + ow + 1):
                if 0 <= y < G.shape[0] and 0 <= x < G.shape[1] and \
                        (y in (i - 1, i + oh) or x in (j - 1, j + ow)):
                    G[y, x] = col
    return G


def sample_colors(num_examples=None) -> dict:
    cols = list(range(1, 10))
    markercol = random.choice(cols)
    remcols = [c for c in cols if c != markercol]
    bgcols = random.sample(remcols, 8)
    return {"markercol": markercol, "bgcols": bgcols}


def generate(diff_lb, diff_ub, max_h, max_w, markercol=None, bgcols=None) -> dict:
    if markercol is None:
        markercol = random.randint(1, 9)
    if bgcols is None:
        bgcols = random.sample([c for c in range(1, 10) if c != markercol], 8)
    for _attempt in range(50):
        h = _unifint(diff_lb, diff_ub, (10, max(10, max_h)))
        w = _unifint(diff_lb, diff_ub, (10, max(10, max_w)))
        oh = random.randint(2, h // 4)
        ow = random.randint(2, w // 4)
        numbgc = _unifint(diff_lb, diff_ub, (1, len(bgcols)))
        bcs = bgcols[:max(1, numbgc)]
        gi = np.array([[random.choice(bcs) for _ in range(w)] for _ in range(h)], dtype=int)
        allinds = [(i, j) for i in range(h) for j in range(w)]
        numbl = _unifint(diff_lb, diff_ub, (0, (h * w) // 2))
        for (i, j) in random.sample(allinds, numbl):
            gi[i, j] = 0
        tocover = set()
        for (i, j) in _occurrences(gi, oh, ow):
            tocover.add((i + random.randint(0, oh - 1), j + random.randint(0, ow - 1)))
        for (i, j) in tocover:
            gi[i, j] = random.choice(bcs)
        noccs = _unifint(diff_lb, diff_ub, (2, max(2, (h * w) // ((oh + 2) * (ow + 2)))))
        inds = set(allinds)
        go = gi.copy()
        succ = 0
        tr = 0
        while tr < 5 * noccs and succ < noccs:
            tr += 1
            cands = [ij for ij in inds if ij[0] <= h - oh and ij[1] <= w - ow]
            if not cands:
                break
            li, lj = random.choice(cands)
            plcd = {(y, x) for y in range(li - 1, li + oh + 1) for x in range(lj - 1, lj + ow + 1)
                    if y in (li - 1, li + oh) or x in (lj - 1, lj + ow)}
            if plcd.issubset(inds):
                succ += 1
                inds -= plcd
                gi[li:li + oh, lj:lj + ow] = 0
                go[li:li + oh, lj:lj + ow] = 0
                for (y, x) in plcd:
                    if succ == 1:
                        gi[y, x] = markercol
                    go[y, x] = markercol
                if succ > 1:
                    lines = [[(li - 1, lj + k) for k in range(ow)],
                             [(li + oh, lj + k) for k in range(ow)],
                             [(li + k, lj - 1) for k in range(oh)],
                             [(li + k, lj + ow) for k in range(oh)]]
                    for ln in lines:
                        y, x = random.choice(ln)
                        gi[y, x] = random.choice(bcs)
        if succ < 2:
            continue
        sol = _solve(gi)
        if sol is None or not np.array_equal(sol, go):
            continue
        return {"input": gi.tolist(), "output": go.tolist()}
    raise RuntimeError("generation failed")


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    H, W = I.shape
    col, r0, c0, bh, bw, _ = _find_marker(I)
    oh, ow = bh - 2, bw - 2
    ops, sels = [], []
    # Copy the marker frame from the input: its full bbox rectangle; the zero interior
    # is transparent, so the clipboard holds just the frame.
    ops.append(28); sels.append([r0, c0, bh - 1, bw - 1])
    G = I.copy()
    # Every all-zero hole of the marker's interior size gets a copy of the frame around it.
    for (i, j) in _occurrences(I, oh, ow):
        y0, x0 = i - 1, j - 1
        if y0 < 0 or x0 < 0:
            continue
        before = G.copy()
        for y in range(bh):
            for x in range(bw):
                if (y in (0, bh - 1) or x in (0, bw - 1)) and y0 + y < H and x0 + x < W:
                    G[y0 + y, x0 + x] = col
        if np.array_equal(before, G):
            continue  # e.g. the marker's own interior: the paste would change nothing
        ops.append(30); sels.append([y0, x0, 0, 0])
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
                        f"num_examples+1 ({num_examples + 1}) for task 890034e9"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 890034e9"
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
                                f"for task 890034e9"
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
                    f"Failed to build a complete episode for task 890034e9 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"890034e9-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
