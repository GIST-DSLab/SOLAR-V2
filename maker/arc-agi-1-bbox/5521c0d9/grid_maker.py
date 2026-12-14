"""
ARC Task: 5521c0d9 (RE-ARC) — LLM-generated grid_maker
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

ROTS = ["id", "rot90", "rot180", "rot270"]


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc = random.choice(cols)
    remcols = [c for c in cols if c != bgc]
    ncols = random.randint(2, 9)
    ccols = random.sample(remcols, ncols)
    return {"bgc": bgc, "ccols": ccols}


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    if b < a:
        b = a
    d = random.uniform(diff_lb, diff_ub)
    return min(b, max(a, int(round(a + (b - a) * d))))


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, ccols=None, rot=None) -> dict:
    if bgc is None:
        bgc = random.randint(0, 9)
    if ccols is None:
        ccols = random.sample([c for c in range(10) if c != bgc], random.randint(2, 9))
    if rot is None:
        rot = random.choice(ROTS)
    if rot in ("rot90", "rot270"):
        hmax, wmax = max_w, max_h
    else:
        hmax, wmax = max_h, max_w
    h = _unifint(diff_lb, diff_ub, (4, max(4, min(30, hmax))))
    w = _unifint(diff_lb, diff_ub, (6, max(6, min(30, wmax))))
    inds = list(range(w))
    while True:
        nobjs = _unifint(diff_lb, diff_ub, (1, w // 3))
        speps = random.sample(inds, nobjs * 2)
        if 0 not in speps and (w - 1) not in speps:
            break
    speps = sorted(speps)
    starts = speps[::2]
    ends = speps[1::2]
    gi = np.full((h, w), bgc, dtype=int)
    go = np.full((h, w), bgc, dtype=int)
    forb = -1
    for sp, ep in zip(starts, ends):
        col = random.choice([c for c in ccols if c != forb])
        forb = col
        hdev = _unifint(diff_lb, diff_ub, (0, h // 2))
        hei = random.choice((hdev, h - hdev))
        hei = min(max(1, hei), h - 1)
        gi[h - hei:h, sp:ep + 1] = col
        top = h - 2 * hei
        go[max(0, top):h - hei, sp:ep + 1] = col
    k = {"id": 0, "rot90": 3, "rot180": 2, "rot270": 1}[rot]
    gi = np.rot90(gi, k)
    go = np.rot90(go, k)
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    # Background: corners are never covered by a bar (bars avoid the first/last
    # column of the base edge and never reach the opposite edge).
    bgc = int(I[0, 0])

    # Bars: 4-connected single-colour components of non-background cells.
    seen = np.zeros((H, W), dtype=bool)
    bars = []
    for r in range(H):
        for c in range(W):
            if seen[r, c] or I[r, c] == bgc:
                continue
            col = I[r, c]
            stack = [(r, c)]
            seen[r, c] = True
            cells = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and not seen[ny, nx] and I[ny, nx] == col:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            ys = [p[0] for p in cells]
            xs = [p[1] for p in cells]
            bars.append((int(col), min(ys), min(xs), max(ys), max(xs)))

    # Base edge: the one edge every bar is attached to.
    def touches(b, side):
        _, r0, c0, r1, c1 = b
        return {"bottom": r1 == H - 1, "top": r0 == 0,
                "left": c0 == 0, "right": c1 == W - 1}[side]
    base = None
    for side in ("bottom", "top", "left", "right"):
        if all(touches(b, side) for b in bars):
            base = side
            break

    ops, sels = [], []

    def rect(r0, c0, r1, c1):
        return [r0, c0, r1 - r0, c1 - c0]

    for col, r0, c0, r1, c1 in bars:
        # Each bar slides away from its base by its own length L; whatever
        # passes the far edge is clipped, so the visible part is m cells deep.
        if base == "bottom":
            L, N = r1 - r0 + 1, H
            m = min(L, N - L)
            sub = (r0, c0, r0 + m - 1, c1); dr, dc, op = -1, 0, 20
        elif base == "top":
            L, N = r1 - r0 + 1, H
            m = min(L, N - L)
            sub = (r1 - m + 1, c0, r1, c1); dr, dc, op = 1, 0, 21
        elif base == "left":
            L, N = c1 - c0 + 1, W
            m = min(L, N - L)
            sub = (r0, c1 - m + 1, r1, c1); dr, dc, op = 0, 1, 22
        else:
            L, N = c1 - c0 + 1, W
            m = min(L, N - L)
            sub = (r0, c0, r1, c0 + m - 1); dr, dc, op = 0, -1, 23
        a0, b0, a1, b1 = sub
        if col != 0:
            # Slide the leading m-deep slice of the bar one cell at a time,
            # re-selecting its rectangle at the current position each step.
            for k in range(m):
                ops.append(op)
                sels.append(rect(a0 + k * dr, b0 + k * dc, a1 + k * dr, b1 + k * dc))
        else:
            # Colour 0 cannot be grabbed by Move/Copy (0 = empty): paint it.
            ops.append(0)
            sels.append(rect(a0 + m * dr, b0 + m * dc, a1 + m * dr, b1 + m * dc))
        # The bar's original footprint becomes background. It still needs paint
        # when bgc != 0 (vacated cells read 0) or when the bar was clipped (its
        # trailing part was never moved and still shows the bar colour).
        if bgc != 0 or m < L:
            ops.append(bgc)
            sels.append(rect(r0, c0, r1, c1))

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
                        f"num_examples+1 ({num_examples + 1}) for task 5521c0d9"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 5521c0d9"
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
                                f"for task 5521c0d9"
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
                    f"Failed to build a complete episode for task 5521c0d9 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"5521c0d9-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
