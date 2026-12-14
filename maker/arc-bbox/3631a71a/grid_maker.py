"""
ARC Task: 3631a71a (RE-ARC) — LLM-generated grid_maker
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
from dsl import *
from utils import *


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    patchcol = random.choice(cols)
    bgc = random.choice([c for c in cols if c != patchcol])
    return {"bgc": bgc, "patchcol": patchcol}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, patchcol=None, **kw) -> dict:
    cols = interval(0, 10, 1)
    if patchcol is None:
        patchcol = choice(cols)
    if bgc is None:
        bgc = choice(remove(patchcol, cols))
    hmax = max(6, min(15, (min(max_h, max_w) + 2) // 2))
    h = unifint(diff_lb, diff_ub, (6, hmax))
    w = h
    remcols = difference(cols, (bgc, patchcol))
    c = canvas(bgc, (h, w))
    inds = sfilter(asindices(c), lambda ij: ij[0] >= ij[1])
    ncols = unifint(diff_lb, diff_ub, (1, 8))
    ccols = sample(remcols, ncols)
    ncells = unifint(diff_lb, diff_ub, (1, len(inds)))
    cells = set(sample(totuple(inds), ncells))
    obj = {(choice(ccols), ij) for ij in cells}
    c = paint(dmirror(paint(c, obj)), obj)
    c = hconcat(c, vmirror(c))
    c = vconcat(c, hmirror(c))
    cutoff = 2
    go = dmirror(dmirror(c[:-cutoff])[:-cutoff])
    gi = tuple(e for e in go)
    forbidden = asindices(canvas(-1, (cutoff, cutoff)))
    dmirrareaL = shift(asindices(canvas(-1, (h*2-2*cutoff, cutoff))), (cutoff, 0))
    dmirrareaT = shift(asindices(canvas(-1, (cutoff, 2*w-2*cutoff))), (0, cutoff))
    inds1 = sfilter(asindices(gi), lambda ij: cutoff <= ij[0] < h and cutoff <= ij[1] < w and ij[0] >= ij[1])
    inds2 = dmirror(inds1)
    inds3 = shift(hmirror(inds1), (h-cutoff, 0))
    inds4 = shift(hmirror(inds2), (h-cutoff, 0))
    inds5 = shift(vmirror(inds1), (0, w-cutoff))
    inds6 = shift(vmirror(inds2), (0, w-cutoff))
    inds7 = shift(hmirror(vmirror(inds1)), (h-cutoff, w-cutoff))
    inds8 = shift(hmirror(vmirror(inds2)), (h-cutoff, w-cutoff))
    f1 = identity
    f2 = dmirror
    f3 = lambda x: hmirror(shift(x, invert((h-cutoff, 0))))
    f4 = lambda x: dmirror(hmirror(shift(x, invert((h-cutoff, 0)))))
    f5 = lambda x: vmirror(shift(x, invert((0, w-cutoff))))
    f6 = lambda x: dmirror(vmirror(shift(x, invert((0, w-cutoff)))))
    f7 = lambda x: vmirror(hmirror(shift(x, invert((h-cutoff, w-cutoff)))))
    f8 = lambda x: dmirror(vmirror(hmirror(shift(x, invert((h-cutoff, w-cutoff))))))
    indsarr = [inds1, inds2, inds3, inds4, inds5, inds6, inds7, inds8]
    farr = [f1, f2, f3, f4, f5, f6, f7, f8]
    ndist = unifint(diff_lb, diff_ub, (1, int((2*h*2*w) ** 0.5)))
    succ = 0
    tr = 0
    maxtr = 10 * ndist
    fullh, fullw = shape(gi)
    while succ < ndist and tr < maxtr:
        tr += 1
        oh = randint(2, h//2+1)
        ow = randint(2, w//2+1)
        loci = randint(0, fullh - oh)
        locj = randint(0, fullw - ow)
        bd = backdrop(frozenset({(loci, locj), (loci + oh - 1, locj + ow - 1)}))
        isleft = set()
        gi2 = fill(gi, patchcol, bd)
        if patchcol in palette(toobject(forbidden, gi2)):
            continue
        oo1 = toindices(sfilter(toobject(dmirrareaL, gi2), lambda cij: cij[0] != patchcol))
        oo2 = toindices(sfilter(toobject(dmirrareaT, gi2), lambda cij: cij[0] != patchcol))
        oo2 = frozenset({(ij[1], ij[0]) for ij in oo2})
        if oo1 | oo2 != dmirrareaL:
            continue
        for ii, ff in zip(indsarr, farr):
            oo = toobject(ii, gi2)
            rem = toindices(sfilter(oo, lambda cij: cij[0] != patchcol))
            if len(rem) > 0:
                isleft = isleft | ff(rem)
        if isleft != inds1:
            continue
        succ += 1
        gi = gi2
    return {'input': [list(r) for r in gi], 'output': [list(r) for r in go]}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    N = I.shape[0]
    M = I.shape[1]

    # symmetry of the (cut) grid: transpose, rows r<->N+1-r (r>=2), cols c<->M+1-c (c>=2)
    def partners(r, c):
        out = [(c, r)] if (c < N and r < M) else []
        if r >= 2:
            out.append((N + 1 - r, c))
        if c >= 2:
            out.append((r, M + 1 - c))
        return out

    def recover_all(p):
        known = I != p
        val = I.copy()
        rec = {}
        for r in range(N):
            for c in range(M):
                if known[r, c]:
                    continue
                seen = {(r, c)}
                q = [(r, c)]
                found = None
                while q and found is None:
                    cur = q.pop(0)
                    for nb in partners(*cur):
                        if nb in seen:
                            continue
                        if not (0 <= nb[0] < N and 0 <= nb[1] < M):
                            continue
                        seen.add(nb)
                        if known[nb]:
                            found = int(I[nb])
                            break
                        q.append(nb)
                if found is None:
                    return None
                rec[(r, c)] = found
        for (r, c), v in rec.items():
            val[r, c] = v
        for r in range(N):
            for c in range(M):
                for nb in partners(r, c):
                    if 0 <= nb[0] < N and 0 <= nb[1] < M and val[nb] != val[r, c]:
                        return None
        return val

    # patch colour: the colour whose removal makes I consistently symmetric
    pal = sorted(set(I.flatten().tolist()))
    if examples:
        hint = Counter()
        for ei, eo in examples:
            ei = np.asarray(ei); eo = np.asarray(eo)
            for col in set(ei.flatten().tolist()) - set(eo.flatten().tolist()):
                hint[col] += 1
        pal = sorted(pal, key=lambda x: -hint[x])
    patch = None
    for p in pal:
        if recover_all(p) is not None:
            patch = p
            break
    if patch is None:
        patch = pal[0]

    G = I.copy()
    ops, sels = [], []
    clip = [None]

    def emit(op, sel):
        ops.append(op); sels.append(list(sel))

    def rect_free(r0, c0, r1, c1):
        if r0 < 0 or c0 < 0 or r1 >= N or c1 >= M:
            return False
        return not (I[r0:r1 + 1, c0:c1 + 1] == patch).any()

    def components(mask):
        seen = np.zeros_like(mask, dtype=bool)
        comps = []
        for r in range(N):
            for c in range(M):
                if mask[r, c] and not seen[r, c]:
                    st = [(r, c)]; seen[r, c] = True; cells = []
                    while st:
                        a, b = st.pop()
                        cells.append((a, b))
                        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            x, y = a + da, b + db
                            if 0 <= x < N and 0 <= y < M and mask[x, y] and not seen[x, y]:
                                seen[x, y] = True; st.append((x, y))
                    comps.append(cells)
        return comps

    def try_rect(r0, c0, r1, c1):
        """Fill rectangle R from a patch-free mirror image of it in I:
        CopyI the mirror region, Paste onto R, mirror R in place."""
        hh, ww = r1 - r0 + 1, c1 - c0 + 1
        options = []
        if c0 >= 2:
            options.append(('V', (r0, M + 1 - c1, r1, M + 1 - c0), [26]))
        if r0 >= 2:
            options.append(('H', (N + 1 - r1, c0, N + 1 - r0, c1), [27]))
        if r0 >= 2 and c0 >= 2:
            options.append(('HV', (N + 1 - r1, M + 1 - c1, N + 1 - r0, M + 1 - c0), [26, 27]))
        if hh == ww:  # transpose = FlipH then Rotate CCW (square only)
            options.append(('T', (c0, r0, c1, r1), [26, 24]))
        for name, (sr0, sc0, sr1, sc1), flips in options:
            if not rect_free(sr0, sc0, sr1, sc1):
                continue
            S = I[sr0:sr1 + 1, sc0:sc1 + 1]
            if name == 'V':
                target = S[:, ::-1]
            elif name == 'H':
                target = S[::-1, :]
            elif name == 'HV':
                target = S[::-1, ::-1]
            else:
                target = S.T
            if not (S != 0).any():
                # mirror source is entirely colour 0: paint the rectangle 0
                emit(0, [r0, c0, hh - 1, ww - 1])
                G[r0:r1 + 1, c0:c1 + 1] = 0
                return True
            before = G.copy()
            sub = G[r0:r1 + 1, c0:c1 + 1]
            sub[S != 0] = S[S != 0]
            if not np.array_equal(before, G):
                padded = np.zeros((30, 30), dtype=int)
                padded[:hh, :ww] = S
                # identical clipboard content needs no new CopyI
                if clip[0] is None or not np.array_equal(clip[0], padded):
                    emit(28, [sr0, sc0, hh - 1, ww - 1])
                    clip[0] = padded
                emit(30, [r0, c0, 0, 0])
            for f in flips:
                sub = G[r0:r1 + 1, c0:c1 + 1]
                if f == 26:
                    new = sub[:, ::-1].copy()
                elif f == 27:
                    new = sub[::-1, :].copy()
                else:
                    new = np.rot90(sub, 1).copy()
                if not np.array_equal(new, sub):
                    emit(f, [r0, c0, hh - 1, ww - 1])
                    G[r0:r1 + 1, c0:c1 + 1] = new
            # cells whose mirror source is colour 0 were not written by Paste
            for i in range(hh):
                for j in range(ww):
                    if target[i, j] == 0 and G[r0 + i, c0 + j] != 0:
                        emit(0, [r0 + i, c0 + j, 0, 0])
                        G[r0 + i, c0 + j] = 0
            return True
        return False

    def partner_value(r, c):
        seen = {(r, c)}
        q = [(r, c)]
        while q:
            cur = q.pop(0)
            for nb in partners(*cur):
                if nb in seen or not (0 <= nb[0] < N and 0 <= nb[1] < M):
                    continue
                seen.add(nb)
                if I[nb] != patch:
                    return int(I[nb])
                q.append(nb)
        return None

    def max_rects(cells):
        left = set(cells)
        rects = []
        while left:
            r0, c0 = min(left)
            c1 = c0
            while (r0, c1 + 1) in left:
                c1 += 1
            r1 = r0
            while all((r1 + 1, c) in left for c in range(c0, c1 + 1)):
                r1 += 1
            rects.append((r0, c0, r1, c1))
            for a in range(r0, r1 + 1):
                for b in range(c0, c1 + 1):
                    left.discard((a, b))
        return rects

    def fill_cells(r0, c0, r1, c1):
        # last resort: paint each patch cell from its symmetric partner
        for a in range(r0, r1 + 1):
            for b in range(c0, c1 + 1):
                if G[a, b] != patch:
                    continue
                v = partner_value(a, b)
                emit(v, [a, b, 0, 0])
                G[a, b] = v

    guard = 0
    while (G == patch).any() and guard < 500:
        guard += 1
        comps = components(G == patch)
        comps.sort(key=lambda cs: min(cs))
        cells = comps[0]
        rs = [a for a, _ in cells]; cs_ = [b for _, b in cells]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs_), max(cs_)
        if (r1 > r0 or c1 > c0) and try_rect(r0, c0, r1, c1):
            continue
        a0, b0, a1, b1 = max_rects(cells)[0]
        if (a1 > a0 or b1 > b0) and try_rect(a0, b0, a1, b1):
            continue
        for a in range(a0, a1 + 1):
            if b1 > b0 and try_rect(a, b0, a, b1):
                continue
            fill_cells(a, b0, a, b1)

    emit(34, [0, 0, N - 1, M - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 3631a71a"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 3631a71a"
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
                                f"for task 3631a71a"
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
                    f"Failed to build a complete episode for task 3631a71a "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"3631a71a-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
