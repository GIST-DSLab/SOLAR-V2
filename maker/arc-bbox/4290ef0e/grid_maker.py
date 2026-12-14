"""
ARC Task: 4290ef0e (RE-ARC) — LLM-generated grid_maker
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
from collections import Counter


def sample_colors(num_examples=None) -> dict:
    bgc = random.randrange(10)
    n_ex = num_examples if num_examples else 3
    variants = [{"center": True}, {"center": False}]
    if n_ex >= 2:
        ex = [dict(v) for v in variants] + [dict(random.choice(variants)) for _ in range(n_ex - 2)]
        random.shuffle(ex)
    else:
        ex = [dict(random.choice(variants)) for _ in range(n_ex)]
    plan = ex + [dict(random.choice(ex))]
    return {"bgc": bgc, "instance_plan": plan}


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0, center=None, **kwargs) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b < a:
            b = a
        lo = a + int(round(lb * (b - a)))
        hi = a + int(round(ub * (b - a)))
        lo, hi = min(lo, hi), max(lo, hi)
        return random.randint(lo, hi)

    if center is None:
        center = random.choice([True, False])
    cols = list(range(10))
    dmax = max(2, min(7, min(max_h, max_w) // 4))
    for _ in range(1000):
        d = unifint(diff_lb, diff_ub, (2, dmax))
        fullh = unifint(diff_lb, diff_ub, (4 * d, max_h))
        fullw = unifint(diff_lb, diff_ub, (4 * d, max_w))
        remcols = [c for c in cols if c != bgc]
        ccols = random.sample(remcols, d)
        quad = np.full((d + 1, d + 1), bgc, dtype=int)
        for idx, c in enumerate(ccols):
            linlen = random.randint(2, d - idx + 1)
            quad[idx:idx + linlen, idx] = c
            quad[idx, idx:idx + linlen] = c
        D = 2 * d + 1
        go = np.full((D, D), bgc, dtype=int)
        go[:d + 1, :d + 1] = quad
        go[:d + 1, d:] = np.where(np.fliplr(quad) != bgc, np.fliplr(quad), go[:d + 1, d:])
        go[d:, :] = np.flipud(go[:d + 1, :])
        if center:
            go[d, d] = random.choice([c for c in remcols if c not in ccols])
        objs = []
        for c in set(go.flatten().tolist()) - {bgc}:
            cells = [(r, cc) for r in range(D) for cc in range(D) if go[r, cc] == c]
            r0 = min(r for r, _ in cells)
            c0 = min(cc for _, cc in cells)
            w = max(cc for _, cc in cells) - c0 + 1
            objs.append((w, c, [(r - r0, cc - c0) for r, cc in cells]))
        objs.sort(key=lambda o: o[0])
        gi = np.full((fullh, fullw), bgc, dtype=int)
        occupied = set()
        ok = True
        for w, c, cells in objs:
            dh = max(0, w // 2 - 1)
            base = [(i, j) for i in range(fullh - w + 1) for j in range(fullw - w + 1)]
            cands = set(base)
            for (a, b) in [(-dh, 0), (0, -dh), (dh, 0), (0, dh)]:
                cands |= {(i + a, j + b) for i, j in base}
            if not cands:
                ok = False
                break
            cands = list(cands)
            succ = False
            inside = []
            for _t in range(10):
                loc = random.choice(cands)
                placed = [(r + loc[0], cc + loc[1]) for r, cc in cells]
                inside = [(r, cc) for r, cc in placed if 0 <= r < fullh and 0 <= cc < fullw]
                if not (set(inside) & occupied):
                    succ = True
                    break
            if not succ:
                ok = False
                break
            for r, cc in inside:
                gi[r, cc] = c
            occupied |= set(inside)
        if ok:
            return {"input": gi.tolist(), "output": go.tolist()}
    raise RuntimeError("generation failed")


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    # background: the canvas colour the generator paints first (objects are sparse)
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    colors = sorted(set(I.flatten().tolist()) - {bgc})
    rings, center_col = [], None
    for c in colors:
        cells = list(zip(*np.where(I == c)))
        if len(cells) == 1:
            center_col = c
            continue
        rmin = min(r for r, _ in cells); rmax = max(r for r, _ in cells)
        cmin = min(x for _, x in cells); cmax = max(x for _, x in cells)
        side = max(rmax - rmin + 1, cmax - cmin + 1)
        # an object may be clipped by the grid edge along one axis only
        r0 = rmax - side + 1 if rmax - side + 1 < 0 else rmin
        c0 = cmax - side + 1 if cmax - side + 1 < 0 else cmin
        rel = set()
        for r, x in cells:
            i, j = int(r - r0), int(x - c0)
            for a, b in [(i, j), (j, i)]:
                for p in (a, side - 1 - a):
                    for q in (b, side - 1 - b):
                        rel.add((p, q))
        arm = 0
        while arm < side and (0, arm) in rel:
            arm += 1
        rings.append((side, c, arm))
    rings.sort(key=lambda t: -t[0])
    D = 2 * len(rings) + 1
    ops, sels = [], []
    # 1. canvas of the output size
    ops.append(33); sels.append([0, 0, D - 1, D - 1])
    # 2. nested frames outermost -> innermost: fill the frame's full square region
    #    with its colour (intended cells = that whole rectangle), then cut the
    #    centred gap out of each of its four sides with background
    for k, (side, c, arm) in enumerate(rings):
        lo, hi = k, D - 1 - k
        ops.append(int(c)); sels.append([lo, lo, hi - lo, hi - lo])
        if 2 * arm < side:
            g0, g1 = lo + arm, hi - arm
            gl = g1 - g0
            ops.append(int(bgc)); sels.append([lo, g0, 0, gl])   # top gap
            ops.append(int(bgc)); sels.append([hi, g0, 0, gl])   # bottom gap
            ops.append(int(bgc)); sels.append([g0, lo, gl, 0])   # left gap
            ops.append(int(bgc)); sels.append([g0, hi, gl, 0])   # right gap
    # 3. centre cell: the single-pixel object's colour, otherwise background
    m = D // 2
    ops.append(int(center_col) if center_col is not None else int(bgc)); sels.append([m, m, 0, 0])
    ops.append(34); sels.append([0, 0, D - 1, D - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 4290ef0e"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 4290ef0e"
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
                                f"for task 4290ef0e"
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
                    f"Failed to build a complete episode for task 4290ef0e "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"4290ef0e-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
