"""
ARC Task: 7c008303 (RE-ARC) — LLM-generated grid_maker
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
    cols = list(range(10))
    bgc = random.choice(cols)
    rem = [c for c in cols if c != bgc]
    linc = random.choice(rem)
    rem.remove(linc)
    fgc = random.choice(rem)
    rem.remove(fgc)
    frem = random.sample(rem, random.randint(1, 4))
    qc = [random.choice(frem) for _ in range(4)]
    return {"bgc": bgc, "linc": linc, "fgc": fgc, "qc": qc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc, linc, fgc, qc, **kw) -> dict:
    def unif(lb, ub):
        if ub <= lb:
            return lb
        d = random.uniform(diff_lb, diff_ub)
        return max(lb, min(ub, lb + int(round(d * (ub - lb)))))

    rot = random.choice([0, 1, 2, 3])
    mh, mw = (max_h, max_w) if rot % 2 == 0 else (max_w, max_h)
    hub = min(13, (mh - 3) // 2)
    wub = min(13, (mw - 3) // 2)
    h = unif(2, max(2, hub)) * 2
    w = unif(2, max(2, wub)) * 2

    go = np.full((h, w), bgc, dtype=int)
    ncd = unif(0, (h * w) // 2)
    nc = random.choice((ncd, h * w - ncd))
    nc = min(max(0, nc), h * w)
    inds = [(i, j) for i in range(h) for j in range(w)]
    for (i, j) in random.sample(inds, nc):
        go[i, j] = fgc

    gi = np.full((h + 3, w + 3), bgc, dtype=int)
    gi[3:, 3:] = go
    gi[2, :] = linc
    gi[:, 2] = linc
    gi[0, 0], gi[0, 1], gi[1, 0], gi[1, 1] = qc

    out = go.copy()
    hh, hw = h // 2, w // 2
    for k, (r0, c0) in enumerate([(0, 0), (0, hw), (hh, 0), (hh, hw)]):
        sub = out[r0:r0 + hh, c0:c0 + hw]
        sub[go[r0:r0 + hh, c0:c0 + hw] == fgc] = qc[k]

    gi = np.rot90(gi, -rot)
    out = np.rot90(out, -rot)
    return {"input": gi.tolist(), "output": out.tolist()}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    # Separator row/column: the only uniform full row/column (always at index 2 or len-3)
    row_line = 2 if np.all(I[2, :] == I[2, 0]) else H - 3
    col_line = 2 if np.all(I[:, 2] == I[0, 2]) else W - 3
    if row_line == 2:
        key_r, fr0, fr1 = 0, 3, H - 1
    else:
        key_r, fr0, fr1 = H - 2, 0, H - 4
    if col_line == 2:
        key_c, fc0, fc1 = 0, 3, W - 1
    else:
        key_c, fc0, fc1 = W - 2, 0, W - 4
    key = I[key_r:key_r + 2, key_c:key_c + 2]
    # Background: the strip beside the 2x2 key (key rows x field columns) is pure bgc
    bgc = int(I[key_r, fc0])
    field = I[fr0:fr1 + 1, fc0:fc1 + 1]
    h, w = field.shape

    ops, sels = [], []
    # 1. Crop the canvas to the field (exact full rectangle)
    ops.append(33)
    sels.append([fr0, fc0, h - 1, w - 1])

    # 2. Each quadrant: recolor its foreground cells to the matching key colour,
    #    one horizontal run of foreground cells (an exact rectangle) at a time
    hh, hw = h // 2, w // 2
    for qi, (r0, c0) in enumerate([(0, 0), (0, hw), (hh, 0), (hh, hw)]):
        col = int(key[qi // 2, qi % 2])
        for r in range(r0, r0 + hh):
            c = c0
            while c < c0 + hw:
                if field[r, c] != bgc:
                    s = c
                    while c < c0 + hw and field[r, c] != bgc:
                        c += 1
                    ops.append(col)
                    sels.append([r, s, 0, c - s - 1])
                else:
                    c += 1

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
                        f"num_examples+1 ({num_examples + 1}) for task 7c008303"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 7c008303"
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
                                f"for task 7c008303"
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
                    f"Failed to build a complete episode for task 7c008303 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"7c008303-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
