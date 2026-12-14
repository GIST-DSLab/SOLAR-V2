"""
ARC Task: d8c310e9 (RE-ARC) — LLM-generated grid_maker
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
    return {"bgc": random.choice(range(10))}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, **kwargs) -> dict:
    def unif(lo, hi):
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            return lo
        d = random.uniform(diff_lb, diff_ub)
        return max(lo, min(hi, lo + round(d * (hi - lo))))
    if bgc is None:
        bgc = random.choice(range(10))
    h = unif(3, max_h)
    w = unif(10, max(10, max_w))
    p = unif(2, (w - 1) // 3)
    remcols = [c for c in range(10) if c != bgc]
    numc = unif(1, 9)
    ccols = random.sample(remcols, numc)
    obj = {}
    for j in range(p):
        numcells = unif(1, h - 1)
        for ii in range(h - 1, h - numcells - 1, -1):
            obj[(ii, j)] = random.choice(ccols)
    fullobj = dict(obj)
    for (i, j), v in obj.items():
        fullobj[(i, j + p)] = v
    addonw = random.randint(0, p)
    leftshift = random.randint(0, addonw)
    fullobj = {(i, j - leftshift): v for (i, j), v in fullobj.items()}
    gi = np.full((h, w), bgc, dtype=int)
    for (i, j), v in fullobj.items():
        if 0 <= j < w:
            gi[i, j] = v
    go = gi.copy()
    for k in range(w // (2 * p) + 2):
        for (i, j), v in fullobj.items():
            jj = j + k * 2 * p
            if 0 <= jj < w:
                go[i, jj] = v
    rk = random.choice([0, 1, 2, 3])
    gi = np.rot90(gi, rk)
    go = np.rot90(go, rk)
    return {"input": [list(map(int, r)) for r in gi],
            "output": [list(map(int, r)) for r in go]}


def derive_operations(I, O):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    corners = [I[0, 0], I[0, wi - 1], I[hi - 1, 0], I[hi - 1, wi - 1]]
    bgc = Counter(int(x) for x in corners).most_common(1)[0][0]

    # Find the rotation that puts the pattern at the bottom-left corner,
    # extending to the right (canonical frame).
    idx = np.arange(hi * wi).reshape(hi, wi)
    k = 0
    for kk in range(4):
        C = np.rot90(I, kk)
        if C[-1, 0] != bgc:
            k = kk
            break
    C = np.rot90(I, k)
    M = np.rot90(idx, k)
    hc, wc = C.shape

    def to_real(r, c):
        return divmod(int(M[r, c]), wi)

    def real_rect(r0, c0, r1, c1):
        a = to_real(r0, c0)
        b = to_real(r1, c1)
        rr0, rr1 = min(a[0], b[0]), max(a[0], b[0])
        cc0, cc1 = min(a[1], b[1]), max(a[1], b[1])
        return rr0, cc0, rr1, cc1

    W = 0
    while W < wc and C[hc - 1, W] != bgc:
        W += 1
    obj_rows = [r for r in range(hc) if np.any(C[r, :W] != bgc)]
    rt = min(obj_rows)
    block = C[rt:, :W]
    p = W
    for q in range(1, W + 1):
        if np.array_equal(block[:, :W - q], block[:, q:]):
            p = q
            break

    ops, sels = [], []
    G = I.copy()
    clip_rect = None
    # one full period of the pattern: the whole rectangle (background included) is intended
    src = real_rect(rt, W - p, hc - 1, W - 1)
    sr0, sc0, sr1, sc1 = src
    S = I[sr0:sr1 + 1, sc0:sc1 + 1]
    sh, sw = S.shape

    t0 = W
    while t0 < wc:
        a = to_real(rt, W - p); b = to_real(rt, min(t0, wc - 1))
        dy, dx = b[0] - a[0], b[1] - a[1]
        pr, pc = sr0 + dy, sc0 + dx
        # simulate paste (clipped to the visible grid)
        newG = G.copy()
        for i in range(sh):
            for j in range(sw):
                v = S[i, j]
                r, c = pr + i, pc + j
                if v != 0 and 0 <= r < hi and 0 <= c < wi:
                    newG[r, c] = v
        if not np.array_equal(newG, G) and 0 <= pr and 0 <= pc:
            if clip_rect != src:
                ops.append(28); sels.append([sr0, sc0, sr1 - sr0, sc1 - sc0])
                clip_rect = src
            ops.append(30); sels.append([pr, pc, 0, 0])
            G = newG
        elif not (0 <= pr and 0 <= pc):
            # paste origin would be off-grid: paste a cropped copy instead
            cr0 = max(0, -pr); cc0 = max(0, -pc)
            sub = (sr0 + cr0, sc0 + cc0, sr1, sc1)
            if not np.array_equal(newG, G):
                if clip_rect != sub:
                    ops.append(28); sels.append([sub[0], sub[1], sub[2] - sub[0], sub[3] - sub[1]])
                    clip_rect = sub
                ops.append(30); sels.append([pr + cr0, pc + cc0, 0, 0])
                G = newG
        # colour-0 cells are transparent to Paste: paint them explicitly
        if bgc != 0:
            for i in range(sh):
                j = 0
                while j < sw:
                    r = pr + i
                    if S[i, j] == 0 and 0 <= r < hi and 0 <= pc + j < wi:
                        j2 = j
                        while j2 + 1 < sw and S[i, j2 + 1] == 0 and 0 <= pc + j2 + 1 < wi:
                            j2 += 1
                        ops.append(0); sels.append([r, pc + j, 0, j2 - j])
                        G[r, pc + j:pc + j2 + 1] = 0
                        j = j2 + 1
                    else:
                        j += 1
        t0 += p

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
                        f"num_examples+1 ({num_examples + 1}) for task d8c310e9"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task d8c310e9"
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
                                f"for task d8c310e9"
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
                    f"Failed to build a complete episode for task d8c310e9 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"d8c310e9-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
