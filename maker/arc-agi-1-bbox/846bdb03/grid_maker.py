"""
ARC Task: 846bdb03 (RE-ARC) — LLM-generated grid_maker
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

VARIANTS = [{"ism": a, "rot": r} for a in (False, True) for r in range(4)]


def sample_colors(num_examples=None) -> dict:
    bgc, dotc, c1, c2 = random.sample(range(10), 4)
    n_ex = num_examples if num_examples else 3
    ex = [dict(v) for v in random.sample(VARIANTS, min(n_ex, len(VARIANTS)))]
    if not any(v["ism"] for v in ex) or all(v["ism"] for v in ex):
        if len(ex) >= 2:
            ex[0]["ism"] = not ex[0]["ism"]
    while len(ex) < n_ex:
        ex.append(dict(random.choice(VARIANTS)))
    random.shuffle(ex)
    plan = ex + [dict(random.choice(ex))]
    return {"bgc": bgc, "dotc": dotc, "c1": c1, "c2": c2, "instance_plan": plan}


def generate(diff_lb, diff_ub, max_h, max_w, bgc, dotc, c1, c2, ism=None, rot=None) -> dict:
    if ism is None:
        ism = random.choice((True, False))
    if rot is None:
        rot = random.randint(0, 3)
    if rot % 2 == 1:
        max_h, max_w = max_w, max_h
    h = unifint(diff_lb, diff_ub, (12, max(12, max_h)))
    w = unifint(diff_lb, diff_ub, (12, max(12, max_w)))
    oh = unifint(diff_lb, diff_ub, (4, h // 2 - 2))
    ow = unifint(diff_lb, diff_ub, (4, w // 2 - 2))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (oh, ow))
    ln1 = connect((1, 0), (oh - 2, 0))
    ln2 = connect((1, ow - 1), (oh - 2, ow - 1))
    go = fill(go, c1, ln1)
    go = fill(go, c2, ln2)
    go = fill(go, dotc, corners(asindices(go)))
    objB = asobject(go)
    bounds = asindices(canvas(-1, (oh - 2, ow - 2)))
    objA = {choice(totuple(bounds))}
    ncells = unifint(diff_lb, diff_ub, (1, ((oh - 2) * (ow - 2)) // 2))
    for k in range(ncells - 1):
        objA.add(choice(totuple((bounds - objA) & mapply(neighbors, objA))))
    while shape(objA) != (oh - 2, ow - 2):
        objA.add(choice(totuple((bounds - objA) & mapply(neighbors, objA))))
    fullinds = asindices(gi)
    loci = randint(0, h - 2 * oh + 2)
    locj = randint(0, w - ow)
    plcdB = shift(objB, (loci, locj))
    plcdi = toindices(plcdB)
    rems = sfilter(fullinds - plcdi, lambda ij: loci + oh <= ij[0] <= h - oh + 2 and ij[1] <= w - ow + 2)
    loc = choice(totuple(rems))
    plcdA = shift(objA, loc)
    mp = center(plcdA)[1]
    plcdAL = sfilter(plcdA, lambda ij: ij[1] < mp)
    plcdAR = plcdA - plcdAL
    plcdA = recolor(c1, plcdAL) | recolor(c2, plcdAR)
    gi = paint(gi, plcdB)
    gi = paint(gi, vmirror(plcdA) if ism else plcdA)
    objA = shift(normalize(plcdA), (1, 1))
    go = paint(go, objA)
    rotf = (identity, rot90, rot180, rot270)[rot]
    gi = rotf(gi)
    go = rotf(go)
    return {"input": gi, "output": go}


def _runs(cells):
    """Group cells into horizontal row runs -> list of bboxes."""
    out = []
    byrow = {}
    for r, c in cells:
        byrow.setdefault(r, []).append(c)
    for r in sorted(byrow):
        cs = sorted(byrow[r])
        s = p = cs[0]
        for c in cs[1:]:
            if c == p + 1:
                p = c
                continue
            out.append([r, s, 0, p - s])
            s = p = c
        out.append([r, s, 0, p - s])
    return out


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    # frame corners: colour whose cells are exactly the 4 corners of their bbox
    r0 = r1 = c0 = c1 = None
    for col in set(I.flatten().tolist()) - {bgc}:
        pts = list(zip(*np.where(I == col)))
        if len(pts) != 4:
            continue
        rs = [p[0] for p in pts]; cs = [p[1] for p in pts]
        a, b, c, d = min(rs), max(rs), min(cs), max(cs)
        if a < b and c < d and set(pts) == {(a, c), (a, d), (b, c), (b, d)}:
            r0, r1, c0, c1 = a, b, c, d
            break
    vertical = I[r0 + 1, c0] != bgc
    acells = [(r, c) for r in range(hi) for c in range(wi)
              if I[r, c] != bgc and not (r0 <= r <= r1 and c0 <= c <= c1)]
    ar0 = min(r for r, _ in acells); ar1 = max(r for r, _ in acells)
    ac0 = min(c for _, c in acells); ac1 = max(c for _, c in acells)
    ah, aw = ar1 - ar0 + 1, ac1 - ac0 + 1
    ops, sels = [], []
    abox = [ar0, ac0, ah - 1, aw - 1]   # A's full bbox: holds only A + background
    shape_cells = {(r - ar0, c - ac0): int(I[r, c]) for r, c in acells}
    if vertical:
        Lc, Rc = int(I[r0 + 1, c0]), int(I[r0 + 1, c1])
        lmin = min(c for (r, c), v in shape_cells.items() if v == Lc)
        rmin = min(c for (r, c), v in shape_cells.items() if v == Rc)
        if lmin > rmin:
            ops.append(26); sels.append(abox)
            shape_cells = {(r, aw - 1 - c): v for (r, c), v in shape_cells.items()}
    else:
        Tc, Bc = int(I[r0, c0 + 1]), int(I[r1, c0 + 1])
        tmin = min(r for (r, c), v in shape_cells.items() if v == Tc)
        bmin = min(r for (r, c), v in shape_cells.items() if v == Bc)
        if tmin > bmin:
            ops.append(27); sels.append(abox)
            shape_cells = {(ah - 1 - r, c): v for (r, c), v in shape_cells.items()}
    dr0, dc0 = r0 + 1, c0 + 1
    cr, cc = ar0, ac0
    # first slide parallel to the frame's side lines (outside the frame), then into it
    steps = []
    if vertical:
        steps += [(0, 1 if dc0 > cc else -1)] * abs(dc0 - cc)
        steps += [(1 if dr0 > cr else -1, 0)] * abs(dr0 - cr)
    else:
        steps += [(1 if dr0 > cr else -1, 0)] * abs(dr0 - cr)
        steps += [(0, 1 if dc0 > cc else -1)] * abs(dc0 - cc)
    opmap = {(-1, 0): 20, (1, 0): 21, (0, 1): 22, (0, -1): 23}
    # track the working grid as ARCLE's Move leaves it (rect zeroed, nonzero pasted)
    G = I.copy()
    G[ar0:ar1 + 1, ac0:ac1 + 1] = bgc
    for (r, c), v in shape_cells.items():
        G[ar0 + r, ac0 + c] = v
    for d in steps:
        ops.append(opmap[d]); sels.append([cr, cc, ah - 1, aw - 1])
        patch = G[cr:cr + ah, cc:cc + aw].copy()
        G[cr:cr + ah, cc:cc + aw] = 0
        cr += d[0]; cc += d[1]
        sub = G[cr:cr + ah, cc:cc + aw]
        sub[patch > 0] = patch[patch > 0]
    # Move cannot carry colour-0 content onto a non-zero background: repaint
    # the object's 0-coloured cells that currently show something else
    if bgc != 0:
        zeros = [(dr0 + r, dc0 + c) for (r, c), v in shape_cells.items()
                 if v == 0 and G[dr0 + r, dc0 + c] != 0]
        for s in _runs(zeros):
            ops.append(0); sels.append(s)
        # the frame edge the object entered through was vacated to 0
        if vertical:
            er = r1 if ar0 > r1 else r0
            ops.append(bgc); sels.append([er, c0 + 1, 0, c1 - c0 - 2])
        else:
            ec = c1 if ac0 > c1 else c0
            ops.append(bgc); sels.append([r0 + 1, ec, r1 - r0 - 2, 0])
    ops.append(33); sels.append([r0, c0, r1 - r0, c1 - c0])
    ops.append(34); sels.append([0, 0, r1 - r0, c1 - c0])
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
                        f"num_examples+1 ({num_examples + 1}) for task 846bdb03"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 846bdb03"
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
                                f"for task 846bdb03"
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
                    f"Failed to build a complete episode for task 846bdb03 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"846bdb03-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
