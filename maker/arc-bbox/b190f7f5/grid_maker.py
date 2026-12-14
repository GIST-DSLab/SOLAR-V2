"""
ARC Task: b190f7f5 (RE-ARC) — LLM-generated grid_maker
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

VARIANTS = [
    {"cat": "h", "src_first": True},
    {"cat": "h", "src_first": False},
    {"cat": "v", "src_first": True},
    {"cat": "v", "src_first": False},
]


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc = random.choice(cols)
    # source colour must be non-zero: Copy/Paste treat 0 as "nothing"
    srccol = random.choice([c for c in cols if c != bgc and c != 0])
    n_ex = num_examples if num_examples else 3
    if n_ex >= len(VARIANTS):
        examples = [dict(v) for v in VARIANTS]
        examples += [dict(random.choice(VARIANTS)) for _ in range(n_ex - len(VARIANTS))]
        random.shuffle(examples)
    else:
        examples = [dict(v) for v in random.sample(VARIANTS, n_ex)]
    plan = examples + [dict(random.choice(examples))]
    return {"bgc": bgc, "srccol": srccol, "instance_plan": plan}


def generate(diff_lb, diff_ub, max_h, max_w, bgc, srccol, cat=None, src_first=None, **kw) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b < a:
            b = a
        d = random.uniform(lb, ub)
        return min(b, max(a, int(round(a + d * (b - a)))))

    if cat is None or src_first is None:
        v = random.choice(VARIANTS)
        cat, src_first = v["cat"], v["src_first"]
    hmax, wmax = 5, 5
    while hmax > 2 and (hmax * hmax > max_h or (cat == "v" and 2 * hmax > max_h)):
        hmax -= 1
    while wmax > 2 and (wmax * wmax > max_w or (cat == "h" and 2 * wmax > max_w)):
        wmax -= 1
    h = unifint(diff_lb, diff_ub, (2, hmax))
    w = unifint(diff_lb, diff_ub, (2, wmax))
    cols = [c for c in range(10) if c != bgc]
    numcd = unifint(diff_lb, diff_ub, (0, (h * w) // 2))
    numc = random.choice((numcd, h * w - numcd))
    numc = min(max(1, numc), h * w - 1)
    numcd2 = unifint(diff_lb, diff_ub, (0, (h * w) // 2))
    numc2 = random.choice((numcd2, h * w - numcd2))
    numc2 = min(max(2, numc2), h * w - 1)
    inds = [(i, j) for i in range(h) for j in range(w)]
    srclocs = random.sample(inds, numc)
    remcols = [c for c in cols if c != srccol]
    numcols = unifint(diff_lb, diff_ub, (2, 8))
    trglocs = random.sample(inds, numc2)
    ccols = random.sample(remcols, numcols)
    fixc1 = random.choice(ccols)
    trgobj = [(fixc1, trglocs[0]), (random.choice([c for c in ccols if c != fixc1]), trglocs[1])]
    trgobj += [(random.choice(ccols), ij) for ij in trglocs[2:]]
    gisrc = np.full((h, w), bgc, dtype=int)
    for (i, j) in srclocs:
        gisrc[i, j] = srccol
    gitrg = np.full((h, w), bgc, dtype=int)
    for col, (i, j) in trgobj:
        gitrg[i, j] = col
    parts = [gisrc, gitrg] if src_first else [gitrg, gisrc]
    gi = np.hstack(parts) if cat == "h" else np.vstack(parts)
    go = np.full((h * h, w * w), bgc, dtype=int)
    for (a, b) in trglocs:
        for (i, j) in srclocs:
            go[a * h + i, b * w + j] = gitrg[a, b]
    return {"input": gi.tolist(), "output": go.tolist()}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    O = np.asarray(O, dtype=int)
    H, W = I.shape

    # candidate splits into two equal halves: rect = (r0, c0, h, w)
    cands = []
    if H % 2 == 0:
        hh = H // 2
        cands.append(((0, 0, hh, W), (hh, 0, hh, W)))
    if W % 2 == 0:
        hw = W // 2
        cands.append(((0, 0, H, hw), (0, hw, H, hw)))
    valid = []
    for A, B in cands:
        pa = I[A[0]:A[0] + A[2], A[1]:A[1] + A[3]]
        pb = I[B[0]:B[0] + B[2], B[1]:B[1] + B[3]]
        sa, sb = set(pa.flatten().tolist()), set(pb.flatten().tolist())
        inter = sa & sb
        if len(inter) != 1:
            continue
        if len(sa) == 2 and len(sb) >= 3:
            valid.append((A, B, next(iter(inter))))
        elif len(sb) == 2 and len(sa) >= 3:
            valid.append((B, A, next(iter(inter))))
    if len(valid) > 1:
        valid = [v for v in valid if (v[0][2] ** 2, v[0][3] ** 2) == O.shape] or valid
    S, T, bgc = valid[0]           # source half, target half, shared background colour
    h, w = S[2], S[3]
    src = I[S[0]:S[0] + h, S[1]:S[1] + w]
    trg = I[T[0]:T[0] + h, T[1]:T[1] + w]
    srccol = [c for c in set(src.flatten().tolist()) if c != bgc][0]

    # 4-connected components of the source pattern (one FloodFill seed each)
    pat = {(i, j) for i in range(h) for j in range(w) if src[i, j] == srccol}
    comps, seen = [], set()
    for p in sorted(pat):
        if p in seen:
            continue
        stack, comp = [p], []
        seen.add(p)
        while stack:
            x, y = stack.pop()
            comp.append((x, y))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (x + dx, y + dy)
                if q in pat and q not in seen:
                    seen.add(q)
                    stack.append(q)
        comps.append(min(comp))

    ho, wo = h * h, w * w
    ops, sels = [], []
    # expand canvas to h^2 x w^2 (full rectangle)
    ops.append(33); sels.append([0, 0, ho - 1, wo - 1])
    # lay the background over the whole canvas (full rectangle intended)
    ops.append(bgc); sels.append([0, 0, ho - 1, wo - 1])
    # copy the whole source-pattern half from the input (full rectangle)
    ops.append(28); sels.append([S[0], S[1], h - 1, w - 1])
    for a in range(h):
        for b in range(w):
            col = int(trg[a, b])
            if col == bgc:
                continue
            r0, c0 = a * h, b * w
            # stamp the pattern into block (a, b)
            ops.append(30); sels.append([r0, c0, 0, 0])
            # recolour each pattern component with the target cell's colour
            if col != srccol:
                for (i, j) in comps:
                    ops.append(10 + col); sels.append([r0 + i, c0 + j, 0, 0])
    ops.append(34); sels.append([0, 0, ho - 1, wo - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task b190f7f5"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task b190f7f5"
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
                                f"for task b190f7f5"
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
                    f"Failed to build a complete episode for task b190f7f5 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"b190f7f5-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
