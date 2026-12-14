"""
ARC Task: 9d9215db (RE-ARC) — LLM-generated grid_maker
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
    return {"bgc": random.choice(range(10))}

def _unifint(diff_lb, diff_ub, lo, hi):
    if hi <= lo:
        return lo
    d = random.uniform(diff_lb, diff_ub)
    return max(lo, min(hi, lo + int(round(d * (hi - lo)))))

def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0) -> dict:
    remcols = [c for c in range(10) if c != bgc]
    hub = max(5, min(14, (max_h - 1) // 2))
    wub = max(5, min(14, (max_w - 1) // 2))
    h = _unifint(diff_lb, diff_ub, 5, hub) * 2 + 1
    w = _unifint(diff_lb, diff_ub, 5, wub) * 2 + 1
    ub = min(h, w) // 4
    nrings = _unifint(diff_lb, diff_ub, 1, ub)
    onlinesbase = [(2 * k + 1, 2 * k + 1) for k in range(ub)]
    gi = np.full((h, w), bgc, dtype=int)
    for ij in random.sample(onlinesbase, nrings):
        gi[ij] = random.choice(remcols)
    linsbase = [(a, b + 2) for a, b in onlinesbase[:-1]]
    nlines = _unifint(diff_lb, diff_ub, 1, len(linsbase))
    linesps = random.sample(linsbase, nlines)
    colors = [random.choice(remcols) for _ in range(nlines)]
    for col, (a, b) in zip(colors, linesps):
        gi[a, b] = col
        gi[b, a] = col
    gb = gi.copy()
    for col, (a, b) in zip(colors, linesps):
        for j in range(b, w - b):
            if j % 2 == 1:
                gb[a, j] = col
        for i in range(b, h - b):
            if i % 2 == 1:
                gb[i, a] = col
    go = gb.copy()
    for m in (gb[:, ::-1], gb[::-1, :], gb[::-1, ::-1]):
        mask = m != bgc
        go[mask] = m[mask]
    k = random.choice([0, 1, 2, 3])
    gi = np.rot90(gi, k)
    go = np.rot90(go, k)
    return {"input": gi.tolist(), "output": go.tolist()}

def derive_operations(I, O, examples=None):
    from collections import Counter
    I = np.asarray(I, dtype=int)
    h, w = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    cr, cc = h // 2, w // 2
    pts = [(r, c) for r in range(h) for c in range(w) if I[r, c] != bgc]
    top = all(r < cr for r, c in pts)
    left = all(c < cc for r, c in pts)
    tf = lambda r, c: (r if top else h - 1 - r, c if left else w - 1 - c)

    G = I.copy()
    clip = None
    ops, sels = [], []

    def emit(op, sel):
        nonlocal G, clip
        r, c, dh, dw = sel
        before = G.copy()
        if op <= 9:
            G[r:r + dh + 1, c:c + dw + 1] = op
        elif op == 29:
            clip = G[r:r + dh + 1, c:c + dw + 1].copy()
            ops.append(op); sels.append(sel)
            return
        elif op == 30:
            ch, cw = clip.shape
            sub = G[r:r + ch, c:c + cw]
            m = clip != 0
            sub[m] = clip[m]
        elif op in (26, 27):
            reg = G[r:r + dh + 1, c:c + dw + 1]
            f = reg[:, ::-1] if op == 26 else reg[::-1, :]
            new = np.zeros_like(reg)
            m = f != 0
            new[m] = f[m]
            G[r:r + dh + 1, c:c + dw + 1] = new
        if not np.array_equal(before, G):
            ops.append(op); sels.append(sel)

    # 1. extend each line marker from its dot toward the centre (in its own quadrant)
    for (r, c) in pts:
        a, b = tf(r, c)
        col = int(I[r, c])
        if b == a + 2:   # horizontal line start
            for j in range(b + 2, cc + 1):
                if j % 2 == 1:
                    rr, c2 = tf(a, j)
                    emit(col, [rr, c2, 0, 0])
        elif a == b + 2:  # vertical line start
            for i in range(a + 2, cr + 1):
                if i % 2 == 1:
                    r2, c2 = tf(i, b)
                    emit(col, [r2, c2, 0, 0])

    # 2. mirror the content half (incl. centre row) left<->right
    ra0 = 0 if top else cr
    ca0 = 0 if left else cc + 1
    pc = cc + 1 if left else 0
    emit(29, [ra0, ca0, cr, cc - 1])     # full rectangle: quadrant (+centre row)
    emit(30, [ra0, pc, 0, 0])
    emit(26, [ra0, pc, cr, cc - 1])      # full rectangle at destination
    # Copy/Paste skip colour-0 content: restore those mirrored cells explicitly
    if bgc != 0:
        for r in range(ra0, ra0 + cr + 1):
            for c in range(ca0, ca0 + cc):
                if G[r, c] == 0:
                    emit(0, [r, w - 1 - c, 0, 0])
    # 3. mirror the content half (full width, excl. centre row) up<->down
    rb0 = 0 if top else cr + 1
    pr = cr + 1 if top else 0
    emit(29, [rb0, 0, cr - 1, w - 1])    # full rectangle: half grid
    emit(30, [pr, 0, 0, 0])
    emit(27, [pr, 0, cr - 1, w - 1])     # full rectangle at destination
    if bgc != 0:
        for r in range(rb0, rb0 + cr):
            for c in range(w):
                if G[r, c] == 0:
                    emit(0, [h - 1 - r, c, 0, 0])

    ops.append(34); sels.append([0, 0, h - 1, w - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 9d9215db"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 9d9215db"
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
                                f"for task 9d9215db"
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
                    f"Failed to build a complete episode for task 9d9215db "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"9d9215db-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
