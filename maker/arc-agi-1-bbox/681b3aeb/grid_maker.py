"""
ARC Task: 681b3aeb (RE-ARC) — LLM-generated grid_maker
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
    bgc, ca, cb = random.sample(range(10), 3)
    return {"bgc": bgc, "ca": ca, "cb": cb}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, ca=None, cb=None, **kw) -> dict:
    from utils import unifint
    from random import choice, randint
    from dsl import (interval, canvas, asindices, totuple, remove, mapply,
                     dneighbors, height, width, fill, normalize, shape, shift,
                     difference, sfilter)
    if bgc is None or ca is None or cb is None:
        bgc, ca, cb = random.sample(range(10), 3)
    fullsuc = False
    while not fullsuc:
        hmax = max(2, min(8, max_h // 3))
        wmax = max(2, min(8, max_w // 3))
        hi = unifint(diff_lb, diff_ub, (2, hmax))
        wi = unifint(diff_lb, diff_ub, (2, wmax))
        h = unifint(diff_lb, diff_ub, (3 * hi, max(3 * hi, max_h)))
        w = unifint(diff_lb, diff_ub, (3 * wi, max(3 * wi, max_w)))
        if hi > w:
            continue
        c = canvas(-1, (hi, hi))
        gi = canvas(bgc, (h, w))
        conda, condb = True, True
        while conda and condb:
            inds = totuple(asindices(c))
            pa = choice(inds)
            reminds = remove(pa, inds)
            pb = choice(reminds)
            reminds = remove(pb, reminds)
            A = {pa}
            B = {pb}
            for k in range(len(reminds)):
                acands = set(reminds) & mapply(dneighbors, A)
                bcands = set(reminds) & mapply(dneighbors, B)
                opts = []
                if len(acands) > 0:
                    opts.append(0)
                if len(bcands) > 0:
                    opts.append(1)
                idx = choice(opts)
                if idx == 0:
                    loc = choice(totuple(acands))
                    A.add(loc)
                else:
                    loc = choice(totuple(bcands))
                    B.add(loc)
                reminds = remove(loc, reminds)
            conda = len(A) == height(A) * width(A)
            condb = len(B) == height(B) * width(B)
        go = fill(c, ca, A)
        go = fill(go, cb, B)
        fullocs = totuple(asindices(gi))
        A = normalize(A)
        B = normalize(B)
        ha, wa = shape(A)
        hb, wb = shape(B)
        minisuc = False
        if not (ha > h or wa > w):
            for kkk in range(10):
                locai = randint(0, h - ha)
                locaj = randint(0, w - wa)
                plcda = shift(A, (locaj, locaj))
                if any(i >= h or j >= w for i, j in plcda):
                    continue
                remlocs = difference(fullocs, plcda)
                remlocs2 = sfilter(remlocs, lambda ij: ij[0] <= h - hb and ij[1] <= w - wb)
                if len(remlocs2) == 0:
                    continue
                ch = choice(remlocs2)
                plcdb = shift(B, (ch))
                if set(plcdb).issubset(set(remlocs2)):
                    minisuc = True
                    break
        if minisuc:
            fullsuc = True
    gi = fill(gi, ca, plcda)
    gi = fill(gi, cb, plcdb)
    return {'input': gi, 'output': go}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    cols = [c for c in sorted(set(I.flatten().tolist())) if c != bgc]
    objs = []
    for col in cols:
        cells = [(r, c) for r in range(H) for c in range(W) if I[r, c] == col]
        r0 = min(r for r, _ in cells); c0 = min(c for _, c in cells)
        objs.append((col, frozenset((r - r0, c - c0) for r, c in cells)))

    def dims(N):
        return max(r for r, _ in N) + 1, max(c for _, c in N) + 1

    def norm(S):
        r0 = min(r for r, _ in S); c0 = min(c for _, c in S)
        return frozenset((r - r0, c - c0) for r, c in S)

    def connected(S):
        S = set(S); st = [next(iter(S))]; seen = {st[0]}
        while st:
            r, c = st.pop()
            for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if nb in S and nb not in seen:
                    seen.add(nb); st.append(nb)
        return len(seen) == len(S)

    # an object touching the bottom edge may have been cut off by the grid border
    touches = {col: any(I[H - 1, c] == col for c in range(W)) for col in cols}
    place = None
    smin = max(max(dims(N)) for _, N in objs)
    for s in range(smin, 31):
        full = {(r, c) for r in range(s) for c in range(s)}
        for fi in range(2):
            colF, NF = objs[fi]; colO, NO = objs[1 - fi]
            hf, wf = dims(NF); ho_, wo_ = dims(NO)
            for fr in range(s - hf + 1):
                for fc in range(s - wf + 1):
                    PF = {(r + fr, c + fc) for r, c in NF}
                    C = full - PF
                    if not C or not connected(C):
                        continue
                    nC = norm(C)
                    if nC == NO or (touches[colO] and
                                    frozenset(x for x in nC if x[0] < ho_) == NO
                                    and dims(nC)[1] == wo_):
                        place = (s, colF, PF, colO, C)
                        break
                if place: break
            if place: break
        if place: break
    s, colF, PF, colO, C = place

    # base = larger piece, painted over the whole square; smaller piece drawn on top
    if len(PF) >= len(C):
        base_col, top_col, top = colF, colO, C
    else:
        base_col, top_col, top = colO, colF, PF

    ops, sels = [], []
    g = np.zeros((30, 30), dtype=int)
    g[:H, :W] = I
    # 1. crop canvas to the s x s assembled-square size
    ops.append(33); sels.append([0, 0, s - 1, s - 1])
    ng = np.zeros((30, 30), dtype=int); ng[:s, :s] = g[:s, :s]; g = ng
    # 2. base layer: whole square (full rectangle) in the larger piece's colour
    if not np.all(g[:s, :s] == base_col):
        ops.append(base_col); sels.append([0, 0, s - 1, s - 1])
        g[:s, :s] = base_col
    # 3. draw the interlocking smaller piece as maximal rectangles
    rem = set(top)
    while rem:
        r, c = min(rem)
        c2 = c
        while (r, c2 + 1) in rem:
            c2 += 1
        r2 = r
        while all((r2 + 1, x) in rem for x in range(c, c2 + 1)):
            r2 += 1
        ops.append(top_col); sels.append([r, c, r2 - r, c2 - c])
        for rr in range(r, r2 + 1):
            for cc in range(c, c2 + 1):
                rem.discard((rr, cc)); g[rr, cc] = top_col
    ops.append(34); sels.append([0, 0, s - 1, s - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 681b3aeb"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 681b3aeb"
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
                                f"for task 681b3aeb"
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
                    f"Failed to build a complete episode for task 681b3aeb "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"681b3aeb-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
