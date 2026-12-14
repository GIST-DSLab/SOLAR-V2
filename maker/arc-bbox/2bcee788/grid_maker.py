"""
ARC Task: 2bcee788 (RE-ARC) — LLM-generated grid_maker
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

def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    if b <= a:
        return a
    d = random.uniform(diff_lb, diff_ub)
    return min(b, max(a, round(a + (b - a) * d)))

def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 3]
    bgc = random.choice(cols)
    sepc = random.choice([c for c in cols if c != bgc])
    # object colour kept non-zero: it must survive Copy/Paste, which treat 0 as empty
    objc = random.choice([c for c in cols if c not in (bgc, sepc, 0)])
    return {"bgc": bgc, "sepc": sepc, "objc": objc}

def generate(diff_lb, diff_ub, max_h, max_w, bgc, sepc, objc, **kw) -> dict:
    L = min(max_h, max_w, 30)   # transforms may transpose, so bound both dims by the min
    h = _unifint(diff_lb, diff_ub, (2, min(20, L - 1)))
    w = _unifint(diff_lb, diff_ub, (2, min(10, (L - 1) // 2)))
    inds = [(i, j) for i in range(h) for j in range(w)]
    spi = random.randint(0, h - 1)
    sp = (spi, w - 1)
    shp = {sp}
    numcellsd = _unifint(diff_lb, diff_ub, (0, (h * w) // 2))
    numc = random.choice((numcellsd, h * w - numcellsd))
    numc = min(max(2, numc), h * w - 1)
    reminds = set(inds) - {sp}

    def nbrs():
        out = set()
        for (i, j) in shp:
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                out.add((i + di, j + dj))
        return out

    for _ in range(numc):
        cand = sorted((reminds - shp) & nbrs())
        if not cand:
            break
        shp.add(random.choice(cand))
    while len({j for _, j in shp}) == 1:
        cand = sorted((reminds - shp) & nbrs())
        shp.add(random.choice(cand))
    fullh = _unifint(diff_lb, diff_ub, (h + 1, L))
    fullw = _unifint(diff_lb, diff_ub, (2 * w + 1, L))
    gi = np.full((fullh, fullw), bgc, dtype=int)
    go = np.full((fullh, fullw), bgc, dtype=int)
    for (i, j) in shp:
        gi[i, j] = objc
        go[i, j] = objc
        go[i, 2 * w - 1 - j] = objc
        if j == w - 1:
            gi[i, w] = sepc
    mfs = [lambda g: g, lambda g: g.T, lambda g: np.rot90(g, 2).T, np.fliplr, np.flipud,
           lambda g: np.rot90(g, 3), lambda g: np.rot90(g, 2), lambda g: np.rot90(g, 1)]
    for fn in random.sample(mfs, random.choice((1, 2))):
        gi = fn(gi)
        go = fn(go)
    go = np.where(go == bgc, 3, go)
    return {"input": np.ascontiguousarray(gi).tolist(), "output": np.ascontiguousarray(go).tolist()}

def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    ops, sels = [], []
    colors = sorted(set(I.flatten().tolist()))

    def bbox(c):
        rs, cs = np.where(I == c)
        return rs.min(), rs.max(), cs.min(), cs.max()

    # background: the colour whose cells span the whole grid (a full bg row and column always exist)
    bgc = None
    for c in colors:
        r0, r1, c0, c1 = bbox(c)
        if r0 == 0 and c0 == 0 and r1 == hi - 1 and c1 == wi - 1:
            bgc = c
            break
    # separator = smaller remaining colour, object = larger
    others = sorted([c for c in colors if c != bgc], key=lambda c: int((I == c).sum()))
    sepc, objc = others[0], others[-1]
    r0, r1, c0, c1 = bbox(objc)
    H, W = r1 - r0 + 1, c1 - c0 + 1
    srs, scs = np.where(I == sepc)
    # mirror direction from where the separator sits relative to the object's box
    if np.all(scs == c1 + 1) and srs.min() >= r0 and srs.max() <= r1:
        dst = (r0, c1 + 1); flip = 26
    elif np.all(scs == c0 - 1) and srs.min() >= r0 and srs.max() <= r1:
        dst = (r0, c0 - W); flip = 26
    elif np.all(srs == r1 + 1):
        dst = (r1 + 1, c0); flip = 27
    else:
        dst = (r0 - H, c0); flip = 27

    # 1. background -> 3: one FloodFill per 4-connected background region of I
    seen = np.zeros_like(I, dtype=bool)
    comps = []
    for r in range(hi):
        for c in range(wi):
            if I[r, c] == bgc and not seen[r, c]:
                stack = [(r, c)]; seen[r, c] = True; n = 0
                while stack:
                    a, b = stack.pop(); n += 1
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        x, y = a + da, b + db
                        if 0 <= x < hi and 0 <= y < wi and not seen[x, y] and I[x, y] == bgc:
                            seen[x, y] = True; stack.append((x, y))
                comps.append((n, r, c))
    if bgc != 3:
        for n, r, c in sorted(comps, key=lambda t: -t[0]):
            ops.append(13); sels.append([int(r), int(c), 0, 0])

    # 2. copy the object's box (object + recoloured background; all non-zero now)
    ops.append(29); sels.append([int(r0), int(c0), int(H - 1), int(W - 1)])
    # 3. paste it just beyond the separator line (overwrites separator cells)
    ops.append(30); sels.append([int(dst[0]), int(dst[1]), 0, 0])
    # 4. mirror the pasted rectangle in place (full rectangle: holds only pasted content)
    ops.append(flip); sels.append([int(dst[0]), int(dst[1]), int(H - 1), int(W - 1)])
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
                        f"num_examples+1 ({num_examples + 1}) for task 2bcee788"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 2bcee788"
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
                                f"for task 2bcee788"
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
                    f"Failed to build a complete episode for task 2bcee788 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"2bcee788-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
