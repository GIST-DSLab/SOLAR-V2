"""
ARC Task: 484b58aa (RE-ARC) — LLM-generated grid_maker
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
    noisec = random.choice(list(range(10)))
    return {"noisec": noisec}


def generate(diff_lb, diff_ub, max_h, max_w, noisec=None, **kwargs) -> dict:
    cols = interval(0, 10, 1)
    if noisec is None:
        noisec = choice(cols)
    h = unifint(diff_lb, diff_ub, (10, max(10, min(30, max_h))))
    w = unifint(diff_lb, diff_ub, (10, max(10, min(30, max_w))))
    hp = unifint(diff_lb, diff_ub, (2, h // 2 - 1))
    wp = unifint(diff_lb, diff_ub, (2, w // 2 - 1))
    pinds = asindices(canvas(-1, (hp, wp)))
    remcols = remove(noisec, cols)
    numc = unifint(diff_lb, diff_ub, (2, 9))
    ccols = sample(remcols, numc)
    pobj = frozenset({(choice(ccols), ij) for ij in pinds})
    go = canvas(-1, (h, w))
    locs = set()
    ofs = randint(1, hp - 1)
    for a in range(2 * (h // hp + 1)):
        for b in range(w // wp + 1):
            loci = hp * a - ofs * b
            locj = wp * b
            locs.add((loci, locj))
            go = paint(go, shift(pobj, (loci, locj)))
    numpatches = unifint(diff_lb, diff_ub, (1, (h * w) // 20))
    gi = tuple(e for e in go)
    places = apply(lbind(shift, pinds), locs)
    succ = 0
    tr = 0
    maxtr = 5 * numpatches
    while succ < numpatches and tr < maxtr:
        tr += 1
        ph = randint(2, 6)
        pw = randint(2, 6)
        loci = randint(0, h - ph)
        locj = randint(0, w - pw)
        ptch = backdrop(frozenset({(loci, locj), (loci + ph - 1, locj + pw - 1)}))
        gi2 = fill(gi, noisec, ptch)
        if pobj in apply(normalize, apply(rbind(toobject, gi2), places)):
            if len(sfilter(gi2, lambda r: noisec not in r)) >= 2 and len(sfilter(dmirror(gi2), lambda r: noisec not in r)) >= 2:
                succ += 1
                gi = gi2
    if succ == 0:
        raise ValueError("no noise patch placed")
    if any(v < 0 for row in go for v in row):
        raise ValueError("tiling left uncovered cells")
    rotf = choice((identity, rot90, rot180, rot270))
    gi = rotf(gi)
    go = rotf(go)
    return {"input": gi, "output": go}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    h, w = I.shape

    # ---- noise colour: the colour every demo input has and no demo output has
    noisec = None
    if examples:
        cand = None
        for ei, eo in examples:
            s = set(np.unique(np.asarray(ei)).tolist()) - set(np.unique(np.asarray(eo)).tolist())
            cand = s if cand is None else (cand & s)
        cand = (cand or set()) & set(np.unique(I).tolist())
        if len(cand) == 1:
            noisec = cand.pop()
    if noisec is None:
        # fallback (verifier logic): colour with fewest 4-connected objects, then fewest cells
        def ncomp(col):
            seen = np.zeros((h, w), bool)
            n = 0
            for r in range(h):
                for c in range(w):
                    if I[r, c] == col and not seen[r, c]:
                        n += 1
                        st = [(r, c)]
                        seen[r, c] = True
                        while st:
                            a, b = st.pop()
                            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                x, y = a + da, b + db
                                if 0 <= x < h and 0 <= y < w and not seen[x, y] and I[x, y] == col:
                                    seen[x, y] = True
                                    st.append((x, y))
            return n
        cnt = Counter(I.flatten().tolist())
        noisec = min(cnt, key=lambda c: (ncomp(c), cnt[c]))

    clean = I != noisec

    # ---- lattice of translations under which the clean cells of I agree.
    stat = {}
    for dr in range(-(h - 1), h):
        for dc in range(-(w - 1), w):
            if dr == 0 and dc == 0:
                continue
            r0, r1 = max(0, -dr), min(h, h - dr)
            c0, c1 = max(0, -dc), min(w, w - dc)
            A = I[r0:r1, c0:c1]
            B = I[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            m = clean[r0:r1, c0:c1] & clean[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            stat[(dr, dc)] = (int(m.sum()), bool(np.array_equal(A[m], B[m])))

    def closure(gens):
        gens = list(gens) + [(-a, -b) for a, b in gens]
        found = set(gens)
        frontier = list(gens)
        while frontier:
            nxt = []
            for a in frontier:
                for b in gens:
                    s2 = (a[0] + b[0], a[1] + b[1])
                    if s2 != (0, 0) and abs(s2[0]) < h and abs(s2[1]) < w and s2 not in found:
                        found.add(s2)
                        nxt.append(s2)
            frontier = nxt
        found.discard((0, 0))
        return found

    # grow the lattice from the best-supported agreeing shifts; reject a
    # generator if the lattice it implies contains a contradicted shift
    cands = sorted((v for v, (n, ok) in stat.items() if ok and n >= 4),
                   key=lambda v: (-stat[v][0], abs(v[0]) + abs(v[1])))
    gens, lattice = [], set()
    for v in cands:
        if v in lattice:
            continue
        L2 = closure(gens + [v])
        if all(stat[u][1] for u in L2):
            gens.append(v)
            lattice = L2
    shifts = sorted(lattice, key=lambda t: (abs(t[0]) + abs(t[1]), t))

    ops, sels = [], []
    grid = I.copy()
    todo = ~clean  # noise cells still to repair

    def source_for(r, c, rh, rw):
        # prefer a clean twin in the INPUT (CopyI); else an already-repaired
        # twin in the working grid (CopyO)
        for use_input in (True, False):
            ok = clean if use_input else ~todo
            for dr, dc in shifts:
                sr, sc = r + dr, c + dc
                if sr < 0 or sc < 0 or sr + rh > h or sc + rw > w:
                    continue
                if ok[sr:sr + rh, sc:sc + rw].all():
                    return sr, sc, use_input
        return None

    def repair_rect(r, c, rh, rw):
        src = source_for(r, c, rh, rw)
        if src is None:
            return False
        sr, sc, use_input = src
        block = (I if use_input else grid)[sr:sr + rh, sc:sc + rw].copy()
        nz = block != 0
        cur = grid[r:r + rh, c:c + rw]
        # Paste is transparent for 0: where the true pattern is 0 the noise
        # must be wiped to 0 first.
        if ((~nz) & (cur != 0)).any():
            ops.append(0); sels.append([r, c, rh - 1, rw - 1])
            grid[r:r + rh, c:c + rw] = 0
            cur = grid[r:r + rh, c:c + rw]
        if (cur[nz] != block[nz]).any():
            ops.append(28 if use_input else 29); sels.append([sr, sc, rh - 1, rw - 1])
            ops.append(30); sels.append([r, c, 0, 0])
            cur[nz] = block[nz]
        todo[r:r + rh, c:c + rw] = False
        return True

    def rects_of_todo():
        mark = todo.copy()
        out = []
        while mark.any():
            rr, cc = np.argwhere(mark)[0]
            ce = cc
            while ce + 1 < w and mark[rr, ce + 1]:
                ce += 1
            re_ = rr
            while re_ + 1 < h and mark[re_ + 1, cc:ce + 1].all():
                re_ += 1
            mark[rr:re_ + 1, cc:ce + 1] = False
            out.append((rr, cc, re_ - rr + 1, ce - cc + 1))
        return out

    progress = True
    while todo.any() and progress:
        progress = False
        for (rr, cc, rh, rw) in rects_of_todo():
            if not todo[rr:rr + rh, cc:cc + rw].all():
                continue
            if repair_rect(rr, cc, rh, rw):
                progress = True
                continue
            for r in range(rr, rr + rh):
                if repair_rect(r, cc, 1, rw):
                    progress = True
                    continue
                for c in range(cc, cc + rw):
                    if todo[r, c] and repair_rect(r, c, 1, 1):
                        progress = True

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
                        f"num_examples+1 ({num_examples + 1}) for task 484b58aa"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 484b58aa"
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
                                f"for task 484b58aa"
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
                    f"Failed to build a complete episode for task 484b58aa "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"484b58aa-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
