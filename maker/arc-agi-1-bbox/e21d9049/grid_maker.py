"""
ARC Task: e21d9049 (RE-ARC) — LLM-generated grid_maker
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


def _parse(I, bgc):
    I = np.asarray(I, dtype=int)
    h, w = I.shape
    nb = I != bgc
    rows = [r for r in range(h) if nb[r].sum() >= 2]
    cols = [c for c in range(w) if nb[:, c].sum() >= 2]
    if len(rows) != 1 or len(cols) != 1:
        return []
    R, C = rows[0], cols[0]
    hset = set(int(c) for c in np.nonzero(nb[R])[0])
    vset = set(int(r) for r in np.nonzero(nb[:, C])[0])
    cross = bool(nb[R, C])
    opts = [(True, True), (True, False), (False, True)] if cross else [(False, False)]
    res = []
    for inH, inV in opts:
        H = sorted(hset if inH else hset - {C})
        V = sorted(vset if inV else vset - {R})
        if len(H) < 2 or len(V) < 2:
            continue
        if H[-1] - H[0] + 1 != len(H) or V[-1] - V[0] + 1 != len(V):
            continue
        pw, ph = len(H), len(V)
        hm = [int(I[R, j]) for j in H if abs(j - C) % pw == 0]
        vm = [int(I[i, C]) for i in V if abs(i - R) % ph == 0]
        if not hm or not vm:
            continue
        allc = set(hm) | set(vm) | ({int(I[R, C])} if cross else set())
        if len(allc) != 1:
            continue
        res.append((R, C, H[0], H[-1], V[0], V[-1]))
    return res


def _tile(I, p):
    R, C, h0, h1, v0, v1 = p
    I = np.asarray(I, dtype=int)
    G = I.copy()
    h, w = I.shape
    ph, pw = v1 - v0 + 1, h1 - h0 + 1
    for r in range(h):
        G[r, C] = I[v0 + (r - v0) % ph, C]
    for c in range(w):
        G[R, c] = I[R, h0 + (c - h0) % pw]
    return G


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, **kw):
    def unifint(lo, hi):
        a, b = lo, max(lo, hi)
        lb = a + int(round((b - a) * diff_lb)); ub = a + int(round((b - a) * diff_ub))
        return random.randint(min(lb, ub), max(lb, ub))
    if bgc is None:
        bgc = random.choice(range(10))
    for _ in range(1000):
        h = unifint(10, min(30, max_h)); w = unifint(10, min(30, max_w))
        ph = unifint(2, 9); pw = unifint(2, 9)
        if ph > h or pw > w:
            continue
        rem = [c for c in range(10) if c != bgc]
        locih = random.randint(0, h - ph); locjh = random.randint(0, w - 1)
        locjw = random.randint(0, w - pw); lociw = random.randint(0, h - 1)
        col = random.choice(rem)
        hb = {(locih + k, locjh): random.choice(rem) for k in range(ph)}
        wb = {(lociw, locjw + k): random.choice(rem) for k in range(pw)}
        hd = [p for p in hb if abs(p[0] - lociw) % ph == 0]
        wd = [p for p in wb if abs(p[1] - locjh) % pw == 0]
        if not hd or not wd:
            continue
        hb[hd[0]] = col
        wb[wd[0]] = col
        if any((p in wb and wb[p] != v) for p, v in hb.items()):
            continue
        gi = np.full((h, w), bgc, dtype=int)
        for (i, j), v in list(hb.items()) + list(wb.items()):
            gi[i, j] = v
        go = gi.copy()
        for k in range(h // ph + 1):
            for s in (k * ph, -k * ph):
                for (i, j), v in hb.items():
                    if 0 <= i + s < h:
                        go[i + s, j] = v
        for k in range(w // pw + 1):
            for s in (k * pw, -k * pw):
                for (i, j), v in wb.items():
                    if 0 <= j + s < w:
                        go[i, j + s] = v
        ps = _parse(gi, bgc)
        if len(ps) != 1 or not np.array_equal(_tile(gi, ps[0]), go):
            continue
        if np.array_equal(gi, go):
            continue
        return {"input": gi.tolist(), "output": go.tolist()}
    raise RuntimeError("failed")


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    h, w = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    ps = _parse(I, bgc)
    R, C, h0, h1, v0, v1 = ps[0]
    ph, pw = v1 - v0 + 1, h1 - h0 + 1
    G = I.copy()
    ops, sels = [], []
    clip = [None, None]

    def paste_cells(src, origin, vertical):
        out = []
        for k, v in enumerate(src):
            r, c = (origin[0] + k, origin[1]) if vertical else (origin[0], origin[1] + k)
            if 0 <= r < h and 0 <= c < w:
                out.append(((r, c), v))
        return out

    def do_bar(vertical):
        if vertical:
            a0, n, per = v0, h, ph
            line = [int(I[r, C]) for r in range(v0, v1 + 1)]
        else:
            a0, n, per = h0, w, pw
            line = [int(I[R, c]) for c in range(h0, h1 + 1)]

        def org(s):
            return (s, C) if vertical else (R, s)

        def region(s, ln):
            return [s, C, ln - 1, 0] if vertical else [R, s, 0, ln - 1]

        shifts = []
        for k in range(1, n // per + 2):
            shifts.append(k * per); shifts.append(-k * per)
        full, partial = [], None
        for s in shifts:
            st = a0 + s
            if st >= n or st + per - 1 < 0:
                continue
            if st >= 0:
                full.append(st)
            else:
                partial = st
        full.sort(key=lambda st: abs(st - a0))
        groups = []
        if partial is not None:
            cut = -partial
            # copy the part of the bar that lands on-grid above/left of the edge
            groups.append((region(a0 + cut, per - cut), line[cut:], [0]))
        groups.append((region(a0, per), line, full))
        for creg, vals, starts in groups:
            plan = []
            Gs = G.copy()
            for st in starts:
                cells = paste_cells(vals, org(st), vertical)
                if vertical:
                    # the crossing row is completed by the horizontal tiling
                    cells = [(p, v) for p, v in cells if p[0] != R]
                eff = any(v != 0 and Gs[p] != v for p, v in cells)
                if eff:
                    for p, v in cells:
                        if v != 0:
                            Gs[p] = v
                plan.append((st, cells, eff))
            need_copy = any(e for _, _, e in plan)
            # reuse the clipboard if it already produces exactly the same pastes
            if need_copy and clip[0] is not None:
                Gt = G.copy()
                for st, _, e in plan:
                    if not e:
                        continue
                    for p, v in paste_cells(clip[0], org(st), clip[1]):
                        if v != 0:
                            Gt[p] = v
                for _, cells, _ in plan:
                    for p, v in cells:
                        if v == 0:
                            Gt[p] = 0
                            Gs[p] = 0
                if np.array_equal(Gt, Gs):
                    need_copy = False
            if need_copy:
                ops.append(28); sels.append(creg)
                clip[0], clip[1] = list(vals), vertical
            for st, cells, e in plan:
                if e:
                    for p, v in paste_cells(clip[0], org(st), clip[1]):
                        if v != 0:
                            G[p] = v
                    o = org(st)
                    ops.append(30); sels.append([o[0], o[1], 0, 0])
                # Paste never writes 0: paint the copy's 0-valued cells explicitly
                for p, v in cells:
                    if v == 0 and G[p] != 0:
                        G[p] = 0
                        ops.append(0); sels.append([p[0], p[1], 0, 0])

    do_bar(True)
    do_bar(False)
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
                        f"num_examples+1 ({num_examples + 1}) for task e21d9049"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task e21d9049"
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
                                f"for task e21d9049"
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
                    f"Failed to build a complete episode for task e21d9049 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"e21d9049-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
