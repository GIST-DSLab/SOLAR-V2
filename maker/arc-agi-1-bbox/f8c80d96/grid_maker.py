"""
ARC Task: f8c80d96 (RE-ARC) — LLM-generated grid_maker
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
from collections import deque

def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 5]
    bgc, linc = random.sample(cols, 2)
    return {"bgc": bgc, "linc": linc}

def generate(diff_lb, diff_ub, max_h, max_w, bgc, linc) -> dict:
    h = unifint(diff_lb, diff_ub, (8, max(8, max_h)))
    w = unifint(diff_lb, diff_ub, (8, max(8, max_w)))
    ow = randint(1, 3 if h > 10 else 2)
    oh = randint(1, 3 if w > 10 else 2)
    loci = randint(-oh + 1, h - 1)
    locj = randint(-ow + 1, w - 1)
    obj = backdrop(frozenset({(loci, locj), (loci + oh - 1, locj + ow - 1)}))
    gi = canvas(bgc, (h, w))
    go = canvas(5, (h, w))
    ulci, ulcj = decrement(ulcorner(obj))
    lrci, lrcj = increment(lrcorner(obj))
    hoffs = randint(2, 4 if h > 12 else 3)
    woffs = randint(2, 4 if w > 12 else 3)
    lns = []
    for k in range(max(h, w) // min(hoffs, woffs) + 1):
        lnx = box(frozenset({(ulci - hoffs * k, ulcj - woffs * k), (lrci + hoffs * k, lrcj + woffs * k)}))
        lns.append(lnx)
    inds = asindices(gi)
    lns = sfilter(lns, lambda ln: len(ln & inds) > 0)
    nlns = len(lns)
    nmissing = unifint(diff_lb, diff_ub, (0, nlns - 2))
    npresent = nlns - nmissing
    for k in range(npresent):
        gi = fill(gi, linc, lns[k])
    for ln in lns:
        go = fill(go, linc, ln)
    return {'input': gi, 'output': go}

def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    cols = sorted(set(I.flatten().tolist()))
    # background = colour that the demonstrations turn into 5
    bgc = None
    if examples:
        for ex_i, ex_o in examples:
            a = np.asarray(ex_i, dtype=int); b = np.asarray(ex_o, dtype=int)
            if a.shape == b.shape:
                m = (b == 5) & (a != 5)
                if m.any():
                    bgc = int(np.bincount(a[m]).argmax()); break
    if bgc is None or bgc not in cols:
        bgc = max(cols, key=lambda c: (I == c).sum())
    others = [c for c in cols if c != bgc]
    linc = others[0]
    L = (I == linc)

    def segs(a, b, c, d):
        # border of rectangle rows a..c, cols b..d as straight clipped segments
        out = []
        raw = [(a, b, a, d), (c, b, c, d), (a + 1, b, c - 1, b), (a + 1, d, c - 1, d)]
        for r0, c0, r1, c1 in raw:
            r0c, r1c = max(r0, 0), min(r1, hi - 1)
            c0c, c1c = max(c0, 0), min(c1, wi - 1)
            if r0c <= r1c and c0c <= c1c:
                out.append((r0c, c0c, r1c, c1c))
        return out

    def mask(sg):
        M = np.zeros((hi, wi), bool)
        for r0, c0, r1, c1 in sg:
            M[r0:r1 + 1, c0:c1 + 1] = True
        return M

    # find the concentric box family (innermost box + spacings) explaining the visible lines
    found = None
    for a in range(-4, hi):
        for oh in (1, 2, 3):
            c = a + oh + 1
            for b in range(-4, wi):
                for ow in (1, 2, 3):
                    d = b + ow + 1
                    s0 = segs(a, b, c, d)
                    if not s0: continue
                    M0 = mask(s0)
                    if not L[M0].all(): continue
                    inner = I[max(a+1,0):max(min(c, hi),0), max(b+1,0):max(min(d, wi),0)]
                    if inner.size == 0 or (inner != bgc).any(): continue
                    for ho in (2, 3, 4):
                        for wo in (2, 3, 4):
                            boxes = []
                            k = 0
                            while True:
                                sg = segs(a - ho*k, b - wo*k, c + ho*k, d + wo*k)
                                if not sg: break
                                boxes.append(sg); k += 1
                            U = np.zeros((hi, wi), bool)
                            for n, sg in enumerate(boxes):
                                U |= mask(sg)
                                if n >= 1 and (U == L).all():
                                    found = (boxes, n + 1, (a + c) / 2, (b + d) / 2)
                                    break
                            if found: break
                        if found: break
                    if found: break
                if found: break
            if found: break
        if found: break
    boxes, npres, cr, cc = found
    ops, sels = [], []
    G = I.copy()
    # draw each missing box, innermost first, one straight line segment at a time
    for sg in boxes[npres:]:
        for r0, c0, r1, c1 in sg:
            ops.append(linc); sels.append([r0, c0, r1 - r0, c1 - c0])
            G[r0:r1 + 1, c0:c1 + 1] = linc
    # recolour each background region to 5, from the centre outward
    seen = np.zeros((hi, wi), bool)
    comps = []
    for r in range(hi):
        for q in range(wi):
            if G[r, q] == bgc and not seen[r, q]:
                cells = []
                dq = deque([(r, q)]); seen[r, q] = True
                while dq:
                    x, y = dq.popleft(); cells.append((x, y))
                    for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
                        nx, ny = x+dx, y+dy
                        if 0 <= nx < hi and 0 <= ny < wi and not seen[nx, ny] and G[nx, ny] == bgc:
                            seen[nx, ny] = True; dq.append((nx, ny))
                seed = min(cells, key=lambda p: ((p[0]-cr)**2 + (p[1]-cc)**2, p))
                comps.append((min((p[0]-cr)**2 + (p[1]-cc)**2 for p in cells), seed))
    comps.sort()
    for _, (r, q) in comps:
        ops.append(15); sels.append([r, q, 0, 0])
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
                        f"num_examples+1 ({num_examples + 1}) for task f8c80d96"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task f8c80d96"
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
                                f"for task f8c80d96"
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
                    f"Failed to build a complete episode for task f8c80d96 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"f8c80d96-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
