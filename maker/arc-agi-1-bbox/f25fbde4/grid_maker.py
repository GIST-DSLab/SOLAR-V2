"""
ARC Task: f25fbde4 (RE-ARC) — LLM-generated grid_maker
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
    fgc = random.choice([c for c in cols if c != bgc])
    return {"bgc": bgc, "fgc": fgc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, fgc=None, **kwargs) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        d = random.uniform(lb, ub)
        return min(b, max(a, int(round(a + (b - a) * d))))

    if bgc is None:
        bgc = random.choice(range(10))
    if fgc is None:
        fgc = random.choice([c for c in range(10) if c != bgc])
    h = unifint(diff_lb, diff_ub, (2, max(2, max_h)))
    w = unifint(diff_lb, diff_ub, (2, max(2, max_w)))
    sh, sw = min(15, h - 1), min(15, w - 1)
    ncd = unifint(diff_lb, diff_ub, (1, max(1, (sh * sw) // 2)))
    nc = min(max(1, ncd), (h - 1) * (w - 1) - 1)
    bounds = {(i, j) for i in range(sh) for j in range(sw)}
    ch = random.choice(sorted(bounds))
    shp = {ch}
    bounds.discard(ch)
    for _ in range(nc):
        nb = set()
        for (r, c) in shp:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr, dc) != (0, 0):
                        nb.add((r + dr, c + dc))
        cand = sorted((bounds - shp) & nb)
        if not cand:
            break
        shp.add(random.choice(cand))
    mr = min(r for r, c in shp)
    mc = min(c for r, c in shp)
    shp = {(r - mr, c - mc) for r, c in shp}
    oh = max(r for r, c in shp) + 1
    ow = max(c for r, c in shp) + 1
    loci = random.randint(0, h - oh)
    locj = random.randint(0, w - ow)
    gi = [[bgc] * w for _ in range(h)]
    for r, c in shp:
        gi[r + loci][c + locj] = fgc
    rows = [r for r in range(h) if any(v != bgc for v in gi[r])]
    colsk = [c for c in range(w) if any(gi[r][c] != bgc for r in range(h))]
    sub = [[gi[r][c] for c in colsk] for r in rows]
    go = []
    for row in sub:
        up = []
        for v in row:
            up += [v, v]
        go.append(list(up))
        go.append(list(up))
    return {"input": gi, "output": go}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    # Background: the shape never spans a full row, so any uniform row is background.
    bgc = None
    for r in range(hi):
        if len(set(I[r].tolist())) == 1:
            bgc = int(I[r, 0])
            break
    if bgc is None:
        from collections import Counter
        bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    rows = [r for r in range(hi) if (I[r] != bgc).any()]
    cols = [c for c in range(wi) if (I[:, c] != bgc).any()]
    r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    oh, ow = r1 - r0 + 1, c1 - c0 + 1
    crop = I[r0:r1 + 1, c0:c1 + 1]
    fgc = int(crop[crop != bgc][0])
    # base layer colour: whichever of the two colours is 0 (paste can't write 0), else bgc
    base = 0 if 0 in (bgc, fgc) else bgc

    ops, sels = [], []
    # 1. Crop to the shape's bounding box (the compress step)
    ops.append(33); sels.append([r0, c0, oh - 1, ow - 1])
    g = np.zeros((2 * oh, 2 * ow), dtype=int)
    g[:oh, :ow] = crop
    # 2. Expand canvas to the doubled size
    ops.append(33); sels.append([0, 0, 2 * oh - 1, 2 * ow - 1])

    def emit(src, dsts, strip, copy_sel, strip_sel, paste_sels):
        clip = src.copy()
        m = clip != 0
        if not m.any() and (g[strip] == base).all():
            return
        if m.any():
            ops.append(29); sels.append(copy_sel)
        if not (g[strip] == base).all():
            g[strip] = base
            ops.append(base); sels.append(strip_sel)
        for ds, ps in zip(dsts, paste_sels):
            sub = g[ds]
            if m.any() and (sub[m] != clip[m]).any():
                sub[m] = clip[m]
                ops.append(30); sels.append(ps)

    # 3. Double each column, right to left
    for j in range(ow - 1, -1, -1):
        src = g[:oh, j:j + 1].copy()
        emit(src,
             [(slice(0, oh), slice(2 * j, 2 * j + 1)),
              (slice(0, oh), slice(2 * j + 1, 2 * j + 2))],
             (slice(0, oh), slice(2 * j, 2 * j + 2)),
             [0, j, oh - 1, 0], [0, 2 * j, oh - 1, 1],
             [[0, 2 * j, 0, 0], [0, 2 * j + 1, 0, 0]])
    # 4. Double each row, bottom to top
    for i in range(oh - 1, -1, -1):
        src = g[i:i + 1, :].copy()
        emit(src,
             [(slice(2 * i, 2 * i + 1), slice(0, 2 * ow)),
              (slice(2 * i + 1, 2 * i + 2), slice(0, 2 * ow))],
             (slice(2 * i, 2 * i + 2), slice(0, 2 * ow)),
             [i, 0, 0, 2 * ow - 1], [2 * i, 0, 1, 2 * ow - 1],
             [[2 * i, 0, 0, 0], [2 * i + 1, 0, 0, 0]])

    ops.append(34); sels.append([0, 0, 2 * oh - 1, 2 * ow - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task f25fbde4"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task f25fbde4"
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
                                f"for task f25fbde4"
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
                    f"Failed to build a complete episode for task f25fbde4 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"f25fbde4-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
