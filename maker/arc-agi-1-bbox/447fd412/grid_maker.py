"""
ARC Task: 447fd412 (RE-ARC) — LLM-generated grid_maker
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
    bgc, indic, mainc = random.sample(range(10), 3)
    return {"bgc": bgc, "indic": indic, "mainc": mainc}


def _unifint(lb, ub, rng):
    a, b = rng
    lo = a + round((b - a) * lb)
    hi = a + round((b - a) * ub)
    return random.randint(min(lo, hi), max(lo, hi))


def _nbrs(i, j):
    return {(i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)}


def generate(diff_lb, diff_ub, max_h, max_w, bgc, indic, mainc) -> dict:
    h = _unifint(diff_lb, diff_ub, (12, max(12, max_h)))
    w = _unifint(diff_lb, diff_ub, (12, max(12, max_w)))
    oh = _unifint(diff_lb, diff_ub, (1, 4))
    ow = _unifint(diff_lb, diff_ub, (1, 4))
    if oh * ow < 3:
        if random.choice((True, False)):
            oh = _unifint(diff_lb, diff_ub, (3, 4))
        else:
            ow = _unifint(diff_lb, diff_ub, (3, 4))
    bounds = {(i, j) for i in range(oh) for j in range(ow)}
    ncells = _unifint(diff_lb, diff_ub, (3, oh * ow))
    obj = {random.choice(sorted(bounds))}
    for _ in range(ncells - 1):
        nb = set()
        for c in obj:
            nb |= _nbrs(*c)
        obj.add(random.choice(sorted((bounds - obj) & nb)))
    mi = min(i for i, j in obj); mj = min(j for i, j in obj)
    obj = {(i - mi, j - mj) for i, j in obj}
    oh = max(i for i, j in obj) + 1; ow = max(j for i, j in obj) + 1
    objt = sorted(obj)
    kk = len(obj)
    nindic = random.randint(1, kk // 2 if kk % 2 == 1 else kk // 2 - 1)
    indicobj = set(random.sample(objt, nindic))
    cobj = [(indic if c in indicobj else mainc, c) for c in objt]
    loci = random.randint(0, h - oh); locj = random.randint(0, w - ow)
    gi = [[bgc] * w for _ in range(h)]
    go = [[bgc] * w for _ in range(h)]
    plcd = [(v, (i + loci, j + locj)) for v, (i, j) in cobj]
    for v, (i, j) in plcd:
        gi[i][j] = v; go[i][j] = v
    near = set()
    for _, c in plcd:
        near |= _nbrs(*c)
    inds = {(i, j) for i in range(h) for j in range(w) if gi[i][j] == bgc} - near
    noccs = _unifint(diff_lb, diff_ub, (1, max(1, (h * w) // (4 * len(plcd)))))
    tr, succ = 0, 0
    while succ < noccs and tr < 5 * noccs:
        tr += 1
        fac = random.randint(1, min(5, min(h, w) // max(oh, ow) - 1))
        outobj = [(v, (i * fac + a, j * fac + b)) for v, (i, j) in cobj
                  for a in range(fac) for b in range(fac)]
        inobj = [x for x in outobj if x[0] == indic]
        hh, ww = oh * fac, ow * fac
        cands = sorted(ij for ij in inds if ij[0] <= h - hh and ij[1] <= w - ww)
        if not cands:
            continue
        li, lj = random.choice(cands)
        outp = [(v, (i + li, j + lj)) for v, (i, j) in outobj if 0 <= i + li < h and 0 <= j + lj < w]
        outpi = {c for _, c in outp}
        if outpi <= inds:
            succ += 1
            nb = set()
            for _, (i, j) in inobj:
                nb |= _nbrs(i + li, j + lj)
            inds = (inds - outpi) - nb
            for v, (i, j) in inobj:
                gi[i + li][j + lj] = v
            for v, (i, j) in outp:
                go[i][j] = v
    return {"input": gi, "output": go}


def _components(I, bgc):
    H, W = I.shape
    seen = np.zeros((H, W), bool)
    comps = []
    for r in range(H):
        for c in range(W):
            if I[r, c] == bgc or seen[r, c]:
                continue
            stack = [(r, c)]; seen[r, c] = True; cells = []
            while stack:
                a, b = stack.pop(); cells.append((a, b))
                for na, nb in _nbrs(a, b):
                    if 0 <= na < H and 0 <= nb < W and not seen[na, nb] and I[na, nb] != bgc:
                        seen[na, nb] = True; stack.append((na, nb))
            comps.append(cells)
    return comps


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    ops, sels = [], []
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    comps = _components(I, bgc)
    multi = [cp for cp in comps if len({I[r, c] for r, c in cp}) > 1]
    if multi:
        # template = the one multi-coloured object
        tmpl = max(multi, key=lambda cp: len({I[r, c] for r, c in cp}))
        others = [cp for cp in comps if cp is not tmpl]
        cnt = Counter(I[r, c] for cp in others for r, c in cp)
        tcols = Counter(I[r, c] for r, c in tmpl)
        indic = cnt.most_common(1)[0][0] if cnt else None
        if indic is not None and indic in tcols:
            mainc = [k for k in tcols if k != indic][0]
            r0 = min(r for r, c in tmpl); c0 = min(c for r, c in tmpl)
            ind_cells = [(r - r0, c - c0) for r, c in tmpl if I[r, c] == indic]
            main_cells = [(r - r0, c - c0) for r, c in tmpl if I[r, c] == mainc]
            th = max(r for r, c in tmpl) - r0 + 1
            tw = max(c for r, c in tmpl) - c0 + 1
            G = I.copy()
            comp_of = {}
            for k, cp in enumerate(comps):
                for x in cp:
                    comp_of[x] = k
            for fac in range(1, 6):
                n_ind = len(ind_cells) * fac * fac
                for r in range(H - th * fac + 1):
                    for c in range(W - tw * fac + 1):
                        ok = True
                        for (a, b) in ind_cells:
                            if not (I[r + a * fac:r + a * fac + fac, c + b * fac:c + b * fac + fac] == indic).all():
                                ok = False; break
                        if not ok:
                            continue
                        for (a, b) in main_cells:
                            if not (I[r + a * fac:r + a * fac + fac, c + b * fac:c + b * fac + fac] == bgc).all():
                                ok = False; break
                        if not ok:
                            continue
                        touched = {comp_of[(r + a * fac + i, c + b * fac + j)]
                                   for (a, b) in ind_cells for i in range(fac) for j in range(fac)}
                        if sum(len(comps[k]) for k in touched) != n_ind:
                            continue
                        # paint each main-colour cell of the template, upscaled to a fac x fac block
                        for (a, b) in sorted(main_cells):
                            rr, cc = r + a * fac, c + b * fac
                            if (G[rr:rr + fac, cc:cc + fac] == mainc).all():
                                continue  # already painted by an overlapping match
                            G[rr:rr + fac, cc:cc + fac] = mainc
                            ops.append(int(mainc))
                            sels.append([rr, cc, fac - 1, fac - 1])  # full fac x fac block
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
                        f"num_examples+1 ({num_examples + 1}) for task 447fd412"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 447fd412"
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
                                f"for task 447fd412"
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
                    f"Failed to build a complete episode for task 447fd412 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"447fd412-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
