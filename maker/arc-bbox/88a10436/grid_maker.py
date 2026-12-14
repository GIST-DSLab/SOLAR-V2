"""
ARC Task: 88a10436 (RE-ARC) — LLM-generated grid_maker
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


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    d = random.uniform(diff_lb, diff_ub)
    return min(max(a, round(a + (b - a) * d)), b)


def sample_colors(num_examples=None) -> dict:
    bgc, fgc = random.sample(range(10), 2)
    return {"bgc": bgc, "fgc": fgc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, fgc=None, **kw) -> dict:
    if bgc is None or fgc is None:
        bgc, fgc = random.sample(range(10), 2)
    cols = list(range(10))
    h = _unifint(diff_lb, diff_ub, (8, max(8, max_h)))
    w = _unifint(diff_lb, diff_ub, (8, max(8, max_w)))
    objh = _unifint(diff_lb, diff_ub, (0, 2))
    objw = _unifint(diff_lb, diff_ub, (0 if objh > 0 else 1, 2))
    objh = objh * 2 + 1
    objw = objw * 2 + 1
    bb = {(i, j) for i in range(objh) for j in range(objw)}
    sp = (objh // 2, objw // 2)
    obj = {sp}
    bb.discard(sp)

    def dn(c):
        i, j = c
        return {(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)}

    def nb(c):
        i, j = c
        return {(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)}

    def front():
        s = set()
        for c in obj:
            s |= dn(c)
        return sorted((bb - obj) & s)

    ncells = _unifint(diff_lb, diff_ub, (max(objh, objw), objh * objw))
    for _ in range(ncells - 1):
        obj.add(random.choice(front()))
    while (max(i for i, j in obj) - min(i for i, j in obj) + 1 != objh or
           max(j for i, j in obj) - min(j for i, j in obj) + 1 != objw):
        obj.add(random.choice(front()))
    remcols = [c for c in cols if c not in (bgc, fgc)]
    ncols = _unifint(diff_lb, diff_ub, (1, 8))
    ccols = random.sample(remcols, ncols)
    objc = [(random.choice(ccols), ij) for ij in sorted(obj)]
    gi = np.full((h, w), bgc, dtype=int)
    go = np.full((h, w), bgc, dtype=int)
    loci = random.randint(0, h - objh)
    locj = random.randint(0, w - objw)
    plcd = [(c, (i + loci, j + locj)) for c, (i, j) in objc]
    for c, (i, j) in plcd:
        gi[i, j] = c
        go[i, j] = c
    allidx = {(i, j) for i in range(h) for j in range(w)}
    pi = {ij for _, ij in plcd}
    nbs = set()
    for c in pi:
        nbs |= nb(c)
    inds = (allidx - pi) - nbs
    nobjs = _unifint(diff_lb, diff_ub, (1, (h * w) // (2 * ncells)))
    maxtrials = 4 * nobjs
    tr = succ = 0
    while succ < nobjs and tr <= maxtrials:
        if len(inds) == 0:
            break
        li, lj = random.choice(sorted(inds))
        plcd = [(c, (i + li, j + lj)) for c, (i, j) in objc]
        pi = {ij for _, ij in plcd}
        if pi.issubset(inds):
            for c, (i, j) in plcd:
                go[i, j] = c
            gi[li + objh // 2, lj + objw // 2] = fgc
            succ += 1
            d = set()
            for c in pi:
                d |= dn(c)
            inds = (inds - pi) - d
        tr += 1
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]

    # 4-connected multicolour components of non-background cells
    seen = np.zeros_like(I, dtype=bool)
    comps = []
    for r in range(hi):
        for c in range(wi):
            if I[r, c] != bgc and not seen[r, c]:
                stack = [(r, c)]
                seen[r, c] = True
                comp = []
                while stack:
                    a, b = stack.pop()
                    comp.append((a, b))
                    for na, nb_ in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                        if 0 <= na < hi and 0 <= nb_ < wi and not seen[na, nb_] and I[na, nb_] != bgc:
                            seen[na, nb_] = True
                            stack.append((na, nb_))
                comps.append(comp)
    tmpl = max(comps, key=len)
    tr0 = min(r for r, c in tmpl); tc0 = min(c for r, c in tmpl)
    th = max(r for r, c in tmpl) - tr0 + 1
    tw = max(c for r, c in tmpl) - tc0 + 1
    cr, cc = th // 2, tw // 2
    tcells = [(r - tr0, c - tc0, int(I[r, c])) for r, c in tmpl]
    markers = sorted(comp[0] for comp in comps if len(comp) == 1)
    origins = [(mr - cr, mc - cc) for mr, mc in markers]

    G = I.copy()
    ops, sels = [], []
    clip = I[tr0:tr0 + th, tc0:tc0 + tw]
    copied = False
    for (orr, oc) in origins:
        newG = G.copy()
        for dr in range(th):
            for dc in range(tw):
                v = clip[dr, dc]
                rr, cc2 = orr + dr, oc + dc
                if v != 0 and 0 <= rr < hi and 0 <= cc2 < wi:
                    newG[rr, cc2] = v
        if np.array_equal(newG, G):
            continue
        if not copied:
            # CopyI the full template bbox (template + its background: a true rectangle)
            ops.append(28); sels.append([tr0, tc0, th - 1, tw - 1])
            copied = True
        # stamp the template centred on this marker
        ops.append(30); sels.append([orr, oc, 0, 0])
        G = newG

    # repair template cells Paste could not write (colour 0) or that a
    # neighbouring stamp's background overwrote; object by object
    for (orr, oc) in [(tr0, tc0)] + origins:
        for dr, dc, v in tcells:
            rr, cc2 = orr + dr, oc + dc
            if G[rr, cc2] != v:
                ops.append(v); sels.append([rr, cc2, 0, 0])
                G[rr, cc2] = v

    ops.append(34); sels.append([0, 0, hi - 1, wi - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 88a10436"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 88a10436"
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
                                f"for task 88a10436"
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
                    f"Failed to build a complete episode for task 88a10436 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"88a10436-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
