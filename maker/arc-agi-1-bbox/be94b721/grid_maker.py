"""
ARC Task: be94b721 (RE-ARC) — LLM-generated grid_maker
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


def sample_colors(num_examples=None) -> dict:
    # Only the background is an episode-level role; the target and distractor colours
    # don't change the rule (the target is picked by size, not by colour).
    return {"bgc": random.randrange(10)}


def _unifint(lb, ub, rng):
    a, b = rng
    lo = a + (b - a) * lb
    hi = a + (b - a) * ub
    return random.randint(int(round(min(lo, hi))), int(round(max(lo, hi))))


def _comps(G):
    # Same-colour 4-connected components: (colour, cells)
    G = np.asarray(G)
    H, W = G.shape
    seen = np.zeros((H, W), bool)
    out = []
    for r in range(H):
        for c in range(W):
            if seen[r, c]:
                continue
            col = G[r, c]
            st = [(r, c)]
            seen[r, c] = True
            cells = []
            while st:
                a, b = st.pop()
                cells.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < H and 0 <= y < W and not seen[x, y] and G[x, y] == col:
                        seen[x, y] = True
                        st.append((x, y))
            out.append((int(col), cells))
    return out


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0, **kw):
    while True:
        h = _unifint(diff_lb, diff_ub, (6, max(6, max_h)))
        w = _unifint(diff_lb, diff_ub, (6, max(6, max_w)))
        no = _unifint(diff_lb, diff_ub, (3, max(3, (h * w) // 16)))
        remcols = [c for c in range(10) if c != bgc]
        nc = _unifint(diff_lb, diff_ub, (no + 1, max(no + 1, 2 * no)))
        allinds = {(i, j) for i in range(h) for j in range(w)}
        dn = lambda p: {(p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)}
        nb = lambda p: {(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)}
        ch = random.choice(sorted(allinds))
        shp = {ch}
        inds = allinds - {ch}
        ok = True
        for _ in range(nc - 1):
            cands = sorted((inds - shp) & set().union(*[dn(p) for p in shp]))
            if not cands:
                ok = False
                break
            shp.add(random.choice(cands))
        if not ok:
            continue
        inds = (inds - shp) - set().union(*[nb(p) for p in shp])
        trgc = random.choice(remcols)
        gi = np.full((h, w), bgc, dtype=int)
        for (i, j) in shp:
            gi[i, j] = trgc
        r0 = min(i for i, _ in shp)
        c0 = min(j for _, j in shp)
        oh = max(i for i, _ in shp) - r0 + 1
        ow = max(j for _, j in shp) - c0 + 1
        go = np.full((oh, ow), bgc, dtype=int)
        for (i, j) in shp:
            go[i - r0, j - c0] = trgc
        for _ in range(no):
            if not inds:
                break
            ch = random.choice(sorted(inds))
            s2 = {ch}
            nc2 = _unifint(diff_lb, diff_ub, (1, nc - 1))
            for _ in range(nc2 - 1):
                cands = sorted((inds - s2) & set().union(*[dn(p) for p in s2]))
                if not cands:
                    break
                s2.add(random.choice(cands))
            col = random.choice(remcols)
            for (i, j) in s2:
                gi[i, j] = col
            inds = (inds - s2) - set().union(*[nb(p) for p in s2])
        # Keep only instances where the rule is unambiguous:
        # the background is the largest component and the target is the unique second largest.
        cs = sorted(_comps(gi), key=lambda x: -len(x[1]))
        if len(cs) < 2 or cs[0][0] != bgc or set(cs[1][1]) != shp:
            continue
        if len(cs) > 2 and len(cs[2][1]) == len(shp):
            continue
        return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    cs = sorted(_comps(I), key=lambda x: -len(x[1]))
    bgc = cs[0][0]                      # largest component = background
    tcol, tcells = cs[1]                # second largest = target object
    r0 = min(r for r, _ in tcells); r1 = max(r for r, _ in tcells)
    c0 = min(c for _, c in tcells); c1 = max(c for _, c in tcells)
    oh, ow = r1 - r0 + 1, c1 - c0 + 1
    ops, sels = [], []
    # Crop the canvas to the target's full bounding rectangle (the whole rectangle is intended)
    if (r0, c0, oh, ow) != (0, 0, hi, wi):
        ops.append(33); sels.append([r0, c0, oh - 1, ow - 1])
    # Erase any other object cells that ended up inside the crop, one object at a time
    for col, cells in cs[2:]:
        if col == bgc:
            continue
        inside = [(r - r0, c - c0) for r, c in cells if r0 <= r <= r1 and c0 <= c <= c1]
        for (r, c) in sorted(inside):
            ops.append(bgc); sels.append([r, c, 0, 0])
    ops.append(34); sels.append([0, 0, oh - 1, ow - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task be94b721"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task be94b721"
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
                                f"for task be94b721"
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
                    f"Failed to build a complete episode for task be94b721 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"be94b721-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
