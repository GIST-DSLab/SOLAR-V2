"""
ARC Task: 6a1e5592 (RE-ARC) — LLM-generated grid_maker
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

ROTS = [0, 1, 2, 3]

def sample_colors(num_examples=None) -> dict:
    cols = [c for c in range(10) if c != 1]
    barc, bgc, objc = random.sample(cols, 3)
    return {"barc": barc, "bgc": bgc, "objc": objc}

def _unifint(lb, ub, bounds):
    a, b = bounds
    if b < a:
        b = a
    d = random.uniform(lb, ub)
    return min(max(a, round(a + (b - a) * d)), b)

def generate(diff_lb, diff_ub, max_h, max_w, barc=None, bgc=None, objc=None, rot=None) -> dict:
    if barc is None or bgc is None or objc is None:
        cols = [c for c in range(10) if c != 1]
        barc, bgc, objc = random.sample(cols, 3)
    if rot is None:
        rot = random.choice(ROTS)
    if rot in (1, 3):
        lim_h, lim_w = max_w, max_h
    else:
        lim_h, lim_w = max_h, max_w
    for _attempt in range(100):
        h = _unifint(diff_lb, diff_ub, (9, min(30, lim_h)))
        w = _unifint(diff_lb, diff_ub, (5, min(30, lim_w)))
        barh = random.randint(3, h // 3)
        maxobjh = h - barh - 1
        nobjs = _unifint(diff_lb, diff_ub, (1, w // 3))
        gi = [[barc] * w for _ in range(barh)] + [[bgc] * w for _ in range(h - barh)]
        go = [row[:] for row in gi]
        allidx = {(i, j) for i in range(h) for j in range(w)}
        iinds = {(i, j) for i in range(h) for j in range(w) if gi[i][j] == bgc}
        oinds = set(allidx)
        barinds = {(i, j) for i in range(barh) for j in range(w)}
        forbmarkers = set()
        placopts = list(range(1, w - 1))
        tr = succ = 0
        maxtr = 10 * nobjs
        ocells_all = set()

        def norm(s):
            if not s:
                return frozenset()
            mi = min(i for i, j in s); mj = min(j for i, j in s)
            return frozenset((i - mi, j - mj) for i, j in s)

        def nbrs8(s):
            out = set()
            for i, j in s:
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di or dj:
                            out.add((i + di, j + dj))
            return out

        while tr < maxtr and succ < nobjs:
            tr += 1
            oh = random.randint(1, maxobjh)
            ow = random.randint(1, min(4, w // 2))
            bounds = {(i, j) for i in range(oh) for j in range(ow)}
            ncells = random.randint(1, oh * ow)
            sp = (0, random.randint(0, ow - 1))
            obj = {sp}
            for _ in range(ncells - 1):
                cand = set()
                for i, j in obj:
                    cand |= {(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)}
                cand = sorted((bounds - obj) & cand)
                obj.add(random.choice(cand))
            obj = set(norm(obj))
            oh = max(i for i, j in obj) + 1
            ow = max(j for i, j in obj) + 1
            markerh = random.randint(1, min(oh, barh - 1))
            markpartn = norm({c for c in obj if c[0] < markerh})
            bad = False
            for k in range(1, markerh + 1):
                if norm({c for c in markpartn if c[0] < k}) in forbmarkers:
                    bad = True
            if bad:
                continue
            for k in range(1, markerh + 1):
                forbmarkers.add(norm({c for c in markpartn if c[0] < k}))
            ps = set(placopts)
            cands = [jj for jj in placopts if set(range(jj, jj + ow + 1)).issubset(ps)]
            if not cands:
                continue
            jloc = random.choice(cands)
            iloc = barh - markerh
            oplcd = {(i + iloc, j + jloc) for i, j in obj}
            if oplcd.issubset(oinds):
                icands = sorted(c for c in iinds if c[0] <= h - oh and c[1] <= w - ow)
                if not icands:
                    continue
                loc = random.choice(icands)
                iplcd = {(i + loc[0], j + loc[1]) for i, j in obj}
                if iplcd.issubset(iinds):
                    succ += 1
                    iinds = (iinds - iplcd) - nbrs8(iplcd)
                    oinds = oinds - oplcd
                    for i, j in iplcd:
                        gi[i][j] = objc
                    for i, j in oplcd & barinds:
                        gi[i][j] = bgc
                    for i, j in oplcd:
                        go[i][j] = 1
                    ocells_all |= oplcd
                    jm = {j for i, j in oplcd}
                    rm = jm | {j - 1 for j in jm} | {j + 1 for j in jm}
                    placopts = sorted(set(placopts) - rm)
            if not placopts:
                break
        if succ == 0:
            continue
        gi = np.array(gi); go = np.array(go)
        go[gi == objc] = bgc
        go[np.array([[(i, j) in ocells_all for j in range(w)] for i in range(h)])] = 1
        gi = np.rot90(gi, k=-rot) if rot else gi
        go = np.rot90(go, k=-rot) if rot else go
        gi = gi.tolist(); go = go.tolist()
        try:
            ops, sels = derive_operations(gi, go)
        except Exception:
            continue
        if len(_NCANDS) != succ or any(n != 1 for n in _NCANDS):
            continue
        if not _replay_ok(gi, go, ops, sels):
            continue
        return {"input": gi, "output": go}
    raise RuntimeError("generation failed")


_NCANDS = []

def _replay_ok(I, O, ops, sels):
    G = np.array(I).copy(); H, W = G.shape
    for op, s in zip(ops, sels):
        r, c, hh, ww = s
        prev = G.copy()
        if op < 10:
            G[r:r + hh + 1, c:c + ww + 1] = op
        elif op < 20:
            col = G[r, c]; st = [(r, c)]; seen = {(r, c)}
            while st:
                a, b = st.pop(); G[a, b] = op - 10
                for na, nb in ((a+1,b),(a-1,b),(a,b+1),(a,b-1)):
                    if 0 <= na < H and 0 <= nb < W and (na, nb) not in seen and G[na, nb] == col:
                        seen.add((na, nb)); st.append((na, nb))
        else:
            break
        if (G == prev).all():
            return False
    return bool((G == np.array(O)).all())


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    ops, sels = [], []
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]

    # bar side: the edge line that is a single non-background colour
    sides = [("top", I[0, :]), ("bottom", I[H - 1, :]), ("left", I[:, 0]), ("right", I[:, W - 1])]
    side = None
    for name, line in sides:
        if len(set(line.tolist())) == 1 and line[0] != bgc:
            side = name
            break
    if side is None:
        ops.append(34); sels.append([0, 0, H - 1, W - 1])
        return ops, sels
    if side == "top":
        C = I.copy(); f = lambda r, c: (r, c)
    elif side == "bottom":
        C = I[::-1, :].copy(); f = lambda r, c: (H - 1 - r, c)
    elif side == "left":
        C = I.T.copy(); f = lambda r, c: (c, r)
    else:
        C = I[:, ::-1].T.copy(); f = lambda r, c: (c, W - 1 - r)
    h, w = C.shape
    barc = int(C[0, 0])
    others = [v for v in set(C.flatten().tolist()) if v not in (barc, bgc)]
    if not others:
        ops.append(34); sels.append([0, 0, H - 1, W - 1])
        return ops, sels
    objc = others[0]
    lb = max(r for r in range(h) if (C[r] == barc).any())

    # objects = 4-connected components of objc
    seen = set(); objs = []
    for r in range(h):
        for c in range(w):
            if C[r, c] == objc and (r, c) not in seen:
                comp = []; st = [(r, c)]; seen.add((r, c))
                while st:
                    a, b = st.pop(); comp.append((a, b))
                    for na, nb in ((a+1,b),(a-1,b),(a,b+1),(a,b-1)):
                        if 0 <= na < h and 0 <= nb < w and (na, nb) not in seen and C[na, nb] == objc:
                            seen.add((na, nb)); st.append((na, nb))
                objs.append(comp)

    # find for each object the slot in the bar its top part fits exactly
    free = (C != barc)
    plans = []
    del _NCANDS[:]
    for comp in objs:
        mi = min(a for a, b in comp); mj = min(b for a, b in comp)
        nrm = [(a - mi, b - mj) for a, b in comp]
        oh = max(a for a, b in nrm) + 1; ow = max(b for a, b in nrm) + 1
        cands = []
        for di in range(0, h - oh + 1):
            for dj in range(0, w - ow + 1):
                cells = [(a + di, b + dj) for a, b in nrm]
                if not all(free[a, b] for a, b in cells):
                    continue
                cs = set(cells)
                top = [(a, b) for a, b in cells if a <= lb]
                if not top:
                    continue
                ok = True
                for a, b in top:
                    for na, nb in ((a-1,b),(a,b-1),(a,b+1)):
                        if (na, nb) in cs:
                            continue
                        if 0 <= na < h and 0 <= nb < w and free[na, nb]:
                            ok = False; break
                    if not ok:
                        break
                if ok:
                    cands.append(cells)
        if not cands:
            continue
        _NCANDS.append(len(cands))
        plans.append((comp, cands[0]))

    plans.sort(key=lambda p: min(b for a, b in p[1]))
    # an object whose source lies under another's destination is handled first
    order = []
    left = list(range(len(plans)))
    srcsets = [set(p[0]) for p in plans]
    while left:
        pick = None
        for k in left:
            dk = set(plans[k][1])
            if not any(dk & srcsets[m] for m in left if m != k):
                pick = k
                break
        if pick is None:
            pick = left[0]
        order.append(pick); left.remove(pick)
    for k in order:
        comp, dest = plans[k]
        # take the object out of the background region
        sr, sc = f(*comp[0])
        ops.append(10 + bgc); sels.append([sr, sc, 0, 0])
        # drop it, recoloured 1, into its matching slot (column runs along the insertion axis)
        cols = {}
        for a, b in dest:
            cols.setdefault(b, []).append(a)
        for b in sorted(cols):
            rows = sorted(cols[b])
            runs = []; s0 = rows[0]; p = rows[0]
            for x in rows[1:]:
                if x == p + 1:
                    p = x
                else:
                    runs.append((s0, p)); s0 = p = x
            runs.append((s0, p))
            for s0, e in runs:
                r1, c1 = f(s0, b); r2, c2 = f(e, b)
                r0, c0 = min(r1, r2), min(c1, c2)
                ops.append(1); sels.append([r0, c0, abs(r1 - r2), abs(c1 - c2)])
    ops.append(34); sels.append([0, 0, H - 1, W - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 6a1e5592"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 6a1e5592"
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
                                f"for task 6a1e5592"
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
                    f"Failed to build a complete episode for task 6a1e5592 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"6a1e5592-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
