"""
ARC Task: 98cf29f8 (RE-ARC) — LLM-generated grid_maker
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
    cols = list(range(10))
    bgc = random.choice(cols)
    objc = random.choice([c for c in cols if c != bgc])
    # the sliding rectangle is relocated with Move ops, which drop 0-valued cells,
    # so keep its colour non-zero
    otherc = random.choice([c for c in cols if c not in (bgc, objc, 0)])
    return {"bgc": bgc, "objc": objc, "otherc": otherc}


def _unif(lb, ub, a, b):
    if b < a:
        b = a
    v = a + int(round((b - a) * random.uniform(lb, ub)))
    return max(a, min(b, v))


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, objc=None, otherc=None) -> dict:
    if bgc is None or objc is None or otherc is None:
        cc = sample_colors()
        bgc, objc, otherc = cc["bgc"], cc["objc"], cc["otherc"]
    h = _unif(diff_lb, diff_ub, 10, max(10, max_h))
    w = _unif(diff_lb, diff_ub, 10, max(10, max_w))
    objh = _unif(diff_lb, diff_ub, 2, h - 5)
    objw = _unif(diff_lb, diff_ub, 2, w - 5)
    loci = random.randint(0, h - objh)
    locj = random.randint(0, w - objw)
    gi = np.full((h, w), bgc, dtype=int)
    gi[loci:loci + objh, locj:locj + objw] = objc
    bmarg = h - (loci + objh)
    rmarg = w - (locj + objw)
    tmarg = loci
    lmarg = locj
    margs = (bmarg, rmarg, tmarg, lmarg)
    options = [i for i, m in enumerate(margs) if m > 2]
    pos = random.choice(options)
    for _ in range(pos):
        gi = np.rot90(gi, -1)
    gi = np.array(gi)
    h, w = gi.shape
    rr, cc_ = np.where(gi == objc)
    low, up, left, right = rr.max(), rr.min(), cc_.min(), cc_.max()
    locis = random.randint(low + 2, h - 2)
    locie = random.randint(locis + 1, h - 1)
    locjs = random.randint(0, min(w - 2, right))
    locje = random.randint(max(locjs + 1, left), w - 1)
    ub = min(right, locje)
    lb = max(left, locjs)
    jloc = random.randint(lb, ub)
    ln_rows = list(range(low + 1, locis))
    gib = gi.copy()
    gi[locis:locie + 1, locjs:locje + 1] = otherc
    for r in ln_rows:
        gi[r, jloc] = otherc
    go = gib.copy()
    L = len(ln_rows)
    go[locis - L:locie + 1 - L, locjs:locje + 1] = otherc
    mfs = [
        lambda a: a,
        lambda a: a.T,
        lambda a: np.rot90(a, 2).T,
        lambda a: np.fliplr(a),
        lambda a: np.flipud(a),
        lambda a: np.rot90(a, -1),
        lambda a: np.rot90(a, 2),
        lambda a: np.rot90(a, 1),
    ]
    nm = random.choice((1, 2))
    for fn in random.sample(mfs, nm):
        gi = fn(gi)
        go = fn(go)
    return {"input": np.array(gi).tolist(), "output": np.array(go).tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    border = list(I[0, :]) + list(I[-1, :]) + list(I[:, 0]) + list(I[:, -1])
    bgc = Counter([int(x) for x in border]).most_common(1)[0][0]

    colors = [int(c) for c in np.unique(I) if c != bgc]
    big_c, oth_c = None, None
    for c in colors:
        rr, cc = np.where(I == c)
        area = (rr.max() - rr.min() + 1) * (cc.max() - cc.min() + 1)
        if area == len(rr) and big_c is None:
            big_c = c
    oth_c = [c for c in colors if c != big_c][0]

    br, bc = np.where(I == big_c)
    bt, bb, bl, bR = br.min(), br.max(), bc.min(), bc.max()
    S = np.argwhere(I == oth_c)
    srows, scols = S[:, 0], S[:, 1]
    rowcnt = Counter(srows.tolist())
    colcnt = Counter(scols.tolist())

    if srows.min() > bb:          # rectangle below, slides up
        rrows = [r for r, k in rowcnt.items() if k >= 2]
        r0, r1 = min(rrows), srows.max()
        cs = [c for r, c in S.tolist() if r0 <= r <= r1]
        c0, c1 = min(cs), max(cs)
        n = r0 - bb - 1
        op, dr, dc = 20, -1, 0
    elif srows.max() < bt:        # above, slides down
        rrows = [r for r, k in rowcnt.items() if k >= 2]
        r0, r1 = srows.min(), max(rrows)
        cs = [c for r, c in S.tolist() if r0 <= r <= r1]
        c0, c1 = min(cs), max(cs)
        n = bt - r1 - 1
        op, dr, dc = 21, 1, 0
    elif scols.min() > bR:        # right, slides left
        rcols = [c for c, k in colcnt.items() if k >= 2]
        c0, c1 = min(rcols), scols.max()
        rs = [r for r, c in S.tolist() if c0 <= c <= c1]
        r0, r1 = min(rs), max(rs)
        n = c0 - bR - 1
        op, dr, dc = 23, 0, -1
    else:                         # left, slides right
        rcols = [c for c, k in colcnt.items() if k >= 2]
        c0, c1 = scols.min(), max(rcols)
        rs = [r for r, c in S.tolist() if c0 <= c <= c1]
        r0, r1 = min(rs), max(rs)
        n = bl - c1 - 1
        op, dr, dc = 22, 0, 1

    h, w = r1 - r0 + 1, c1 - c0 + 1
    dr0, dc0 = r0 + dr * n, c0 + dc * n
    # swept region (src..dst union) minus dst = trail left behind (a rectangle)
    ur0, ur1 = min(r0, dr0), max(r1, dr0 + h - 1)
    uc0, uc1 = min(c0, dc0), max(c1, dc0 + w - 1)
    if dr < 0:
        tr = [dr0 + h, ur1, uc0, uc1]
    elif dr > 0:
        tr = [ur0, dr0 - 1, uc0, uc1]
    elif dc < 0:
        tr = [ur0, ur1, dc0 + w, uc1]
    else:
        tr = [ur0, ur1, uc0, dc0 - 1]

    ops, sels = [], []
    if oth_c != 0:
        r, c = r0, c0
        for _ in range(n):
            # rectangle selection contains exactly the otherc block, nothing else
            ops.append(op); sels.append([int(r), int(c), int(h - 1), int(w - 1)])
            r += dr; c += dc
        if bgc != 0:
            # trail of zeros the slide left behind (full rectangle)
            ops.append(bgc)
            sels.append([int(tr[0]), int(tr[2]), int(tr[1] - tr[0]), int(tr[3] - tr[2])])
    else:
        # colour 0 cannot be carried by Move: clear swept area, paint block at destination
        ops.append(bgc); sels.append([int(ur0), int(uc0), int(ur1 - ur0), int(uc1 - uc0)])
        ops.append(0); sels.append([int(dr0), int(dc0), int(h - 1), int(w - 1)])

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
                        f"num_examples+1 ({num_examples + 1}) for task 98cf29f8"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 98cf29f8"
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
                                f"for task 98cf29f8"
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
                    f"Failed to build a complete episode for task 98cf29f8 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"98cf29f8-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
