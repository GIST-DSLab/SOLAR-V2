"""
ARC Task: 6aa20dc0 (RE-ARC) — LLM-generated grid_maker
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


def _unifint(lb, ub, bounds):
    a, b = bounds
    if b <= a:
        return a
    d = random.uniform(lb, ub)
    return int(min(max(a, round(a + (b - a) * d)), b))


_TF = [
    lambda a: a,
    lambda a: a.T,
    lambda a: a[:, ::-1],
    lambda a: a[::-1, ::-1].T,
    lambda a: a[::-1, :],
]


def sample_colors(num_examples=None) -> dict:
    bgc, fgc, c1, c2 = random.sample(range(10), 4)
    return {"bgc": bgc, "fgc": fgc, "c1": c1, "c2": c2}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=0, fgc=1, c1=2, c2=3, **kw) -> dict:
    h = _unifint(diff_lb, diff_ub, (min(10, max_h), max_h))
    w = _unifint(diff_lb, diff_ub, (min(10, max_w), max_w))
    od = _unifint(diff_lb, diff_ub, (2, 4))
    ncellsextra = random.randint(1, max(1, (od ** 2 - 2) // 2))
    pool = [(i, j) for i in range(od) for j in range(od)
            if (i, j) not in ((0, 0), (od - 1, od - 1))]
    extra = set(random.sample(pool, ncellsextra))
    extra.add(random.choice([(0, 1), (1, 0)]))
    extra.add(random.choice([(od - 2, od - 1), (od - 1, od - 2)]))
    A = np.full((od, od), -1, dtype=int)
    A[0, 0] = c1
    A[od - 1, od - 1] = c2
    for (i, j) in extra:
        A[i, j] = fgc
    m = A.T != -1
    A[m] = A.T[m]
    if random.choice((True, False)):
        A = A[::-1, :].copy()
    gi = np.full((h, w), bgc, dtype=int)
    loci = random.randint(0, h - od)
    locj = random.randint(0, w - od)
    sub = gi[loci:loci + od, locj:locj + od]
    sub[A != -1] = A[A != -1]
    go = gi.copy()
    avail = np.ones((h, w), dtype=bool)
    avail[max(0, loci - 1):loci + od + 1, max(0, locj - 1):locj + od + 1] = False
    nocc = _unifint(diff_lb, diff_ub, (1, max(1, (h * w) // (od ** 2 * 2))))
    succ, tr, maxtr = 0, 0, 4 * nocc
    while succ < nocc and tr < maxtr:
        tr += 1
        fac = random.randint(1, 4)
        mf1 = random.choice(_TF)
        mf2 = random.choice(_TF)
        M = mf2(mf1(A))
        C = np.repeat(np.repeat(M, fac, 0), fac, 1)
        ohx, owx = C.shape
        cands = [(i, j) for i in range(h) for j in range(w)
                 if avail[i, j] and i <= h - ohx and j <= w - owx]
        if not cands:
            continue
        i, j = random.choice(cands)
        cm = C != -1
        if not np.all(avail[i:i + ohx, j:j + owx][cm]):
            continue
        succ += 1
        avail[max(0, i - 1):i + ohx + 1, max(0, j - 1):j + owx + 1] = False
        gsub = gi[i:i + ohx, j:j + owx]
        nf = cm & (C != fgc)
        gsub[nf] = C[nf]
        osub = go[i:i + ohx, j:j + owx]
        osub[cm] = C[cm]
    return {"input": gi.tolist(), "output": go.tolist()}


def _components(I, bgc):
    h, w = I.shape
    seen = np.zeros((h, w), dtype=bool)
    comps = []
    for r in range(h):
        for c in range(w):
            if I[r, c] == bgc or seen[r, c]:
                continue
            stack = [(r, c)]
            seen[r, c] = True
            cells = []
            while stack:
                a, b = stack.pop()
                cells.append((a, b))
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        x, y = a + da, b + db
                        if 0 <= x < h and 0 <= y < w and not seen[x, y] and I[x, y] != bgc:
                            seen[x, y] = True
                            stack.append((x, y))
            comps.append(cells)
    return comps


def derive_operations(I, O=None, examples=None):
    import sys
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    ops, sels = [], []
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    comps = _components(I, bgc)

    # fill colour: the colour the demonstrations add
    fgc = None
    if examples:
        cnt = Counter()
        for ei, eo in examples:
            ei = np.asarray(ei, dtype=int)
            eo = np.asarray(eo, dtype=int)
            if ei.shape == eo.shape:
                d = ei != eo
                cnt.update(eo[d].tolist())
        if cnt:
            fgc = cnt.most_common(1)[0][0]
    # Colours are redrawn per instance, so the colour the demonstrations added is
    # not this instance's fill colour. Read it from the instance itself (the
    # multi-colour template component); fall back to the demonstrations only if
    # the grid has no such component.
    best = max(comps, key=lambda cs: len({I[a, b] for a, b in cs})) if comps else []
    if best:
        fgc = Counter(I[a, b] for a, b in best).most_common(1)[0][0]

    if fgc is not None and comps:
        # template = all components carrying the fill colour
        tcells = [p for cs in comps if any(I[a, b] == fgc for a, b in cs) for p in cs]
        rs = [p[0] for p in tcells]
        cs_ = [p[1] for p in tcells]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs_), max(cs_)
        T = I[r0:r1 + 1, c0:c1 + 1]
        occs = []
        seen = set()
        for fac in range(1, 5):
            for t1 in _TF:
                for t2 in _TF:
                    M = np.ascontiguousarray(t2(t1(T)))
                    C = np.repeat(np.repeat(M, fac, 0), fac, 1)
                    ph, pw = C.shape
                    if ph > hi or pw > wi:
                        continue
                    nf = (C != bgc) & (C != fgc)
                    if not nf.any():
                        continue
                    fm = C == fgc
                    nfs = set(zip(*np.nonzero(nf)))
                    nring = set()
                    for (a, b) in nfs:
                        for (da, db) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            q = (a + da, b + db)
                            if q not in nfs:
                                nring.add(q)
                    for i in range(hi - ph + 1):
                        for j in range(wi - pw + 1):
                            if (i, j, fac) in seen:
                                continue
                            win = I[i:i + ph, j:j + pw]
                            if not np.array_equal(win[nf], C[nf]):
                                continue
                            if np.any(win[fm] != bgc):
                                continue
                            ok = True
                            for (a, b) in nring:
                                x, y = i + a, j + b
                                if 0 <= x < hi and 0 <= y < wi and I[x, y] != bgc:
                                    ok = False
                                    break
                            if not ok:
                                continue
                            if not np.any(M == fgc):
                                continue
                            seen.add((i, j, fac))
                            occs.append((i, j, fac, M.copy()))

        # pick matches covering every marker cell exactly once
        tmask = np.zeros((hi, wi), dtype=bool)
        tmask[r0:r1 + 1, c0:c1 + 1] = True
        markers = [(a, b) for a in range(hi) for b in range(wi)
                   if I[a, b] != bgc and not tmask[a, b]]
        info = []
        for (i, j, fac, M) in occs:
            ph, pw = M.shape[0] * fac, M.shape[1] * fac
            Cu = np.repeat(np.repeat(M, fac, 0), fac, 1)
            cells = frozenset((i + a, j + b) for a in range(ph) for b in range(pw)
                              if Cu[a, b] != bgc)
            info.append(cells)
        by_cell = {}
        for k, cells in enumerate(info):
            for p in cells:
                by_cell.setdefault(p, []).append(k)

        chosen = []
        covered = set()

        def dfs():
            rest = [p for p in markers if p not in covered]
            if not rest:
                return True
            p = rest[0]
            for k in by_cell.get(p, []):
                cells = info[k]
                if cells & covered:
                    continue
                chosen.append(k)
                covered.update(cells)
                if dfs():
                    return True
                chosen.pop()
                covered.difference_update(cells)
            return False

        sys.setrecursionlimit(10000)
        if dfs():
            occs = [occs[k] for k in chosen]
        occs.sort(key=lambda o: (o[0], o[1]))

        for (i, j, fac, M) in occs:
            # paint this occurrence's missing fill cells: one rectangle per row-run of template cells
            for a in range(M.shape[0]):
                b = 0
                while b < M.shape[1]:
                    if M[a, b] == fgc:
                        b0 = b
                        while b < M.shape[1] and M[a, b] == fgc:
                            b += 1
                        ops.append(int(fgc))
                        sels.append([i + a * fac, j + b0 * fac, fac - 1, (b - b0) * fac - 1])
                    else:
                        b += 1

    ops.append(34)
    sels.append([0, 0, hi - 1, wi - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 6aa20dc0"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 6aa20dc0"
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
                                f"for task 6aa20dc0"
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
                    f"Failed to build a complete episode for task 6aa20dc0 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"6aa20dc0-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
