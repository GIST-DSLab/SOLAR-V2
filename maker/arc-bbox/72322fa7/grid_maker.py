"""
ARC Task: 72322fa7 (RE-ARC) — LLM-generated grid_maker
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


def _unifint(diff_lb, diff_ub, bounds):
    a, b = bounds
    d = random.uniform(diff_lb, diff_ub)
    return min(max(a, round(a + (b - a) * d)), b)


def sample_colors(num_examples=None) -> dict:
    # Only the canvas colour is episode-level; the object colour pairs are per-instance
    # and the rule (complete each partial copy from the full two-coloured template) is
    # independent of which colours they are.
    return {"bgc": random.randrange(10)}


def _neigh(cells):
    out = set()
    for (i, j) in cells:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    out.add((i + di, j + dj))
    return out


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=None, **kw) -> dict:
    if bgc is None:
        bgc = random.randrange(10)
    h = _unifint(diff_lb, diff_ub, (10, max(10, max_h)))
    w = _unifint(diff_lb, diff_ub, (10, max(10, max_w)))
    remcols = [c for c in range(10) if c != bgc]
    nobjs = _unifint(diff_lb, diff_ub, (1, 4))
    ccols = random.sample(remcols, 2 * nobjs)
    cpairs = list(zip(ccols[:nobjs], ccols[nobjs:]))
    objs = []
    gi = [[bgc] * w for _ in range(h)]
    inds = {(i, j) for i in range(h) for j in range(w)}
    for ca, cb in cpairs:
        oh = _unifint(diff_lb, diff_ub, (1, 4))
        ow = _unifint(diff_lb, diff_ub, (2 if oh == 1 else 1, 4))
        if random.choice((True, False)):
            oh, ow = ow, oh
        bounds = {(i, j) for i in range(oh) for j in range(ow)}
        obj = {random.choice(sorted(bounds))}
        ncells = random.randint(2, oh * ow)
        for _ in range(ncells - 1):
            obj.add(random.choice(sorted((bounds - obj) & _neigh(obj))))
        mi = min(i for i, j in obj)
        mj = min(j for i, j in obj)
        objn = {(i - mi, j - mj) for i, j in obj}
        objt = sorted(objn)
        apart = set(random.sample(objt, random.randint(1, len(objt) - 1)))
        o = {(ca if c in apart else cb, c) for c in objt}
        cands = [(a, b) for (a, b) in inds
                 if all((a + i, b + j) in inds for i, j in objn)]
        if not cands:
            continue
        a, b = random.choice(sorted(cands))
        plcdi = set()
        for col, (i, j) in o:
            gi[a + i][b + j] = col
            plcdi.add((a + i, b + j))
        inds = (inds - plcdi) - _neigh(plcdi)
        objs.append(o)
    if not objs:
        raise ValueError("no objects placed")
    avgs = sum(len(o) for o in objs) / len(objs)
    ub = max(1, int((h * w) // (avgs * 2)))
    noccs = _unifint(diff_lb, diff_ub, (1, ub))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    go = [row[:] for row in gi]
    while tr < maxtr and succ < noccs:
        tr += 1
        o = random.choice(objs)
        ca, cb = sorted({c for c, _ in o})
        oh = max(i for _, (i, j) in o) + 1
        ow = max(j for _, (i, j) in o) + 1
        cands = [ij for ij in inds if ij[0] <= h - oh and ij[1] <= w - ow]
        if not cands:
            continue
        a, b = random.choice(sorted(cands))
        plcdi = {(a + i, b + j) for _, (i, j) in o}
        if plcdi <= inds:
            succ += 1
            inds = (inds - plcdi) - _neigh(plcdi)
            col = random.choice((ca, cb))
            for c, (i, j) in o:
                go[a + i][b + j] = c
                if c == col:
                    gi[a + i][b + j] = c
    return {"input": gi, "output": go}


def _components(I, bgc):
    H, W = I.shape
    seen = np.zeros((H, W), bool)
    comps = []
    for r in range(H):
        for c in range(W):
            if I[r, c] == bgc or seen[r, c]:
                continue
            stack = [(r, c)]
            seen[r, c] = True
            cells = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and not seen[ny, nx] and I[ny, nx] != bgc:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            comps.append(cells)
    return comps


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape

    # Background = the canvas colour (majority colour), confirmed by the demonstrations.
    cnt = Counter(I.flatten().tolist())
    bgc = cnt.most_common(1)[0][0]
    if examples:
        votes = Counter()
        for ex in examples:
            ei = ex["input"] if isinstance(ex, dict) else ex[0]
            ei = np.asarray(ei, dtype=int)
            votes[Counter(ei.flatten().tolist()).most_common(1)[0][0]] += 1
        cand = votes.most_common(1)[0][0]
        if cand in cnt:
            bgc = cand

    # Templates: the complete two-coloured objects visible in I.
    templates = []
    for cells in _components(I, bgc):
        cols = {int(I[r, c]) for r, c in cells}
        if len(cols) != 2:
            continue
        r0 = min(r for r, c in cells)
        c0 = min(c for r, c in cells)
        templates.append([(int(I[r, c]), (r - r0, c - c0)) for r, c in cells])

    G = I.copy()
    ops, sels = [], []
    for tmpl in templates:
        tcols = sorted({c for c, _ in tmpl})
        for col in tcols:
            # the single-colour part of the template
            part = [(i, j) for c, (i, j) in tmpl if c == col]
            pi = min(i for i, j in part)
            pj = min(j for i, j in part)
            ph = max(i for i, j in part) - pi
            pw = max(j for i, j in part) - pj
            pset = {(i - pi, j - pj) for i, j in part}
            # every place in I where exactly this part occurs
            for a in range(H - ph):
                for b in range(W - pw):
                    ok = True
                    for i in range(ph + 1):
                        for j in range(pw + 1):
                            if ((i, j) in pset) != (I[a + i, b + j] == col):
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        continue
                    oa, ob = a - pi, b - pj   # template origin anchored on this part
                    # complete the other colour of the template at this occurrence,
                    # one horizontal run (a rectangle) at a time
                    for oc in tcols:
                        if oc == col:
                            continue
                        tgt = sorted((oa + i, ob + j) for c, (i, j) in tmpl
                                     if c == oc and 0 <= oa + i < H and 0 <= ob + j < W
                                     and G[oa + i, ob + j] != oc)
                        tset = set(tgt)
                        done = set()
                        for (r, c) in tgt:
                            if (r, c) in done:
                                continue
                            e = c
                            while (r, e + 1) in tset:
                                e += 1
                            for x in range(c, e + 1):
                                done.add((r, x))
                                G[r, x] = oc
                            ops.append(oc)
                            sels.append([r, c, 0, e - c])

    ops.append(34)
    sels.append([0, 0, H - 1, W - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 72322fa7"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 72322fa7"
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
                                f"for task 72322fa7"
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
                    f"Failed to build a complete episode for task 72322fa7 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"72322fa7-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
