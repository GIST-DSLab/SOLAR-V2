"""
ARC Task: 3345333e (RE-ARC) — LLM-generated grid_maker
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
    return {"bgc": random.randrange(10)}


def _unifint(lb, ub, rng):
    a, b = rng
    d = random.uniform(lb, ub)
    return int(round(a + (b - a) * d)) if b >= a else a


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, **kw):
    if bgc is None:
        bgc = random.randrange(10)
    mx = min(max_h, max_w)
    h = _unifint(diff_lb, diff_ub, (10, mx))
    w = _unifint(diff_lb, diff_ub, (10, mx))
    oh = _unifint(diff_lb, diff_ub, (4, h - 2))
    ow = _unifint(diff_lb, diff_ub, (4, (w - 2) // 2))
    nc = _unifint(diff_lb, diff_ub, (min(oh, ow), (oh * ow) // 3 * 2))
    shp = {(0, 0)}
    bounds = {(i, j) for i in range(oh) for j in range(ow)}

    def nbrs(s):
        out = set()
        for (i, j) in s:
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di or dj:
                        out.add((i + di, j + dj))
        return out

    for _ in range(nc):
        cand = sorted((bounds - shp) & nbrs(shp))
        if not cand:
            break
        shp.add(random.choice(cand))

    def hgt(s): return max(i for i, j in s) - min(i for i, j in s) + 1
    def wid(s): return max(j for i, j in s) - min(j for i, j in s) + 1

    while hgt(shp) < 3 or wid(shp) < 3:
        cand = sorted((bounds - shp) & nbrs(shp))
        shp.add(random.choice(cand))
    W = wid(shp)
    mn = min(j for i, j in shp)
    mx_ = max(j for i, j in shp)
    vm = {(i, mn + mx_ - j) for i, j in shp}
    if random.choice((True, False)):
        vm = {(i, j) for i, j in vm if j != W - 1}
    wv = wid(vm)
    comb = shp | {(i, j - wv) for i, j in vm}
    mi = min(i for i, j in comb); mj = min(j for i, j in comb)
    shp = {(i - mi, j - mj) for i, j in comb}
    oh, ow = hgt(shp), wid(shp)
    if oh > h - 2 or ow > w - 2:
        raise ValueError("too big")
    objc, occcol = random.sample([c for c in range(10) if c != bgc], 2)
    loci = random.randint(1, h - oh - 1)
    locj = random.randint(1, w - ow - 1)
    shp = {(i + loci, j + locj) for i, j in shp}
    go = np.full((h, w), bgc, dtype=int)
    for i, j in shp:
        go[i, j] = objc
    boxh = _unifint(diff_lb, diff_ub, (2, oh - 1))
    boxw = _unifint(diff_lb, diff_ub, (2, ow // 2))
    ulci = random.randint(loci - 1, loci + oh - boxh + 1)
    ulcj = random.randint(locj + ow // 2 + 1, locj + ow - boxw + 1)
    gi = go.copy()
    gi[max(0, ulci):ulci + boxh, max(0, ulcj):ulcj + boxw] = occcol
    mfs = [lambda g: g, lambda g: g.T, lambda g: np.rot90(g, 2).T, np.fliplr, np.flipud,
           lambda g: np.rot90(g, 3), lambda g: np.rot90(g, 2), lambda g: np.rot90(g, 1)]
    for fn in random.sample(mfs, random.choice((1, 2))):
        gi = fn(gi); go = fn(go)
    if gi.shape[0] > max_h or gi.shape[1] > max_w:
        raise ValueError("oversize")
    if (gi == go).all():
        raise ValueError("no change")
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    # background = most common colour on the grid border (as the verifier does)
    border = list(I[0, :]) + list(I[-1, :]) + list(I[:, 0]) + list(I[:, -1])
    bgc = Counter(border).most_common(1)[0][0]
    others = [c for c in np.unique(I).tolist() if c != bgc]
    # occluder = the colour whose cells form a full rectangle
    occ = None
    for c in others:
        rs, cs = np.where(I == c)
        if len(rs) == (rs.max() - rs.min() + 1) * (cs.max() - cs.min() + 1):
            occ = c
            break
    objc = [c for c in others if c != occ][0]
    rs, cs = np.where(I == occ)
    r0, r1, c0, c1 = rs.min(), rs.max(), cs.min(), cs.max()
    obj = set(zip(*np.where(I == objc)))
    bg = set(zip(*np.where(I == bgc)))
    # find the mirror axis: mirrored object never lands on background, max self-overlap
    best = None
    for axis in ("v", "h"):
        n = W if axis == "v" else H
        for a in range(0, 2 * n - 1):
            if axis == "v":
                m = {(r, a - c) for r, c in obj}
                src = (r0, r1, a - c1, a - c0)
            else:
                m = {(a - r, c) for r, c in obj}
                src = (a - r1, a - r0, c0, c1)
            if src[0] < 0 or src[2] < 0 or src[1] >= H or src[3] >= W:
                continue
            if not (src[1] < r0 or src[0] > r1 or src[3] < c0 or src[2] > c1):
                continue
            if m & bg:
                continue
            score = len(m & obj)
            if best is None or score > best[0]:
                best = (score, axis, src)
    _, axis, (sr0, sr1, sc0, sc1) = best
    ops, sels = [], []
    occ_box = [int(r0), int(c0), int(r1 - r0), int(c1 - c0)]  # full occluder rectangle
    # Paste cannot write colour 0: lay a 0 base under the occluder when 0 is a scene colour
    if 0 in (bgc, objc):
        ops.append(0); sels.append(occ_box)
    clip = I[sr0:sr1 + 1, sc0:sc1 + 1]
    if not (clip != 0).any():
        # mirror side is entirely the zero colour: the base already completes it
        ops.append(34); sels.append([0, 0, H - 1, W - 1])
        return ops, sels
    # copy the unoccluded mirror-side rectangle, paste it over the occluder
    ops.append(28); sels.append([int(sr0), int(sc0), int(sr1 - sr0), int(sc1 - sc0)])
    ops.append(30); sels.append([int(r0), int(c0), 0, 0])
    # simulate to check whether the in-place mirror is visible
    g = I.copy()
    if 0 in (bgc, objc):
        g[r0:r1 + 1, c0:c1 + 1] = 0
    reg = g[r0:r1 + 1, c0:c1 + 1]
    reg[clip != 0] = clip[clip != 0]
    flipped = np.fliplr(reg) if axis == "v" else np.flipud(reg)
    if not (flipped == reg).all():
        # mirror the whole occluder rectangle in place
        ops.append(26 if axis == "v" else 27); sels.append(occ_box)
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
                        f"num_examples+1 ({num_examples + 1}) for task 3345333e"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 3345333e"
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
                                f"for task 3345333e"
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
                    f"Failed to build a complete episode for task 3345333e "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"3345333e-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
