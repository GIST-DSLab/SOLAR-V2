"""
ARC Task: 228f6490 (RE-ARC) — LLM-generated grid_maker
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
    sqc = random.choice([c for c in cols if c != bgc])
    return {"bgc": bgc, "sqc": sqc}


def _dneighbors(ij):
    i, j = ij
    return {(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)}


def _normalize(cells):
    mi = min(i for i, _ in cells)
    mj = min(j for _, j in cells)
    return frozenset((i - mi, j - mj) for i, j in cells)


def _unifint(lb, ub, bounds):
    a, b = bounds
    if b < a:
        b = a
    lo = a + (b - a) * lb
    hi = a + (b - a) * ub
    return random.randint(int(round(lo)), int(round(hi)))


def generate(diff_lb, diff_ub, max_h=30, max_w=30, bgc=0, sqc=1, **kw) -> dict:
    remcols = [c for c in range(10) if c not in (bgc, sqc)]
    while True:
        h = _unifint(diff_lb, diff_ub, (10, max(10, max_h)))
        w = _unifint(diff_lb, diff_ub, (10, max(10, max_w)))
        nsq = _unifint(diff_lb, diff_ub, (1, max(1, (h * w) // 50)))
        gi = [[bgc] * w for _ in range(h)]
        go = [[bgc] * w for _ in range(h)]
        inds = {(i, j) for i in range(h) for j in range(w)}
        forbidden = []
        succ, tr, maxtr = 0, 0, 5 * nsq
        while tr < maxtr and succ < nsq:
            tr += 1
            oh = random.randint(3, 6)
            ow = random.randint(3, 6)
            bd = {(i, j) for i in range(oh) for j in range(ow)}
            bounds = {(i, j) for i in range(1, oh - 1) for j in range(1, ow - 1)}
            obj = {random.choice(sorted(bounds))}
            ncells = random.randint(1, (oh - 2) * (ow - 2))
            for _ in range(ncells - 1):
                nb = set()
                for c in obj:
                    nb |= _dneighbors(c)
                obj.add(random.choice(sorted((bounds - obj) & nb)))
            sqcands = [ij for ij in inds if ij[0] <= h - oh and ij[1] <= w - ow]
            if not sqcands:
                continue
            loc = random.choice(sorted(sqcands))
            bdplcd = {(i + loc[0], j + loc[1]) for i, j in bd}
            if bdplcd.issubset(inds):
                tmpinds = inds - bdplcd
                inobjn = _normalize(obj)
                ih = max(i for i, _ in inobjn) + 1
                iw = max(j for _, j in inobjn) + 1
                cands = [ij for ij in inds if ij[0] <= h - ih and ij[1] <= w - iw]
                if not cands:
                    continue
                loc2 = random.choice(sorted(cands))
                inobjplcd = {(i + loc2[0], j + loc2[1]) for i, j in inobjn}
                bdnorm = frozenset(bd - obj)
                if inobjplcd.issubset(tmpinds) and bdnorm not in forbidden and inobjn not in forbidden:
                    forbidden.append(bdnorm)
                    forbidden.append(inobjn)
                    succ += 1
                    nb = set()
                    for c in inobjplcd:
                        nb |= _dneighbors(c)
                    inds = (inds - (bdplcd | inobjplcd)) - nb
                    col = random.choice(remcols)
                    oplcd = {(i + loc[0], j + loc[1]) for i, j in obj}
                    for (i, j) in bdplcd:
                        go[i][j] = sqc
                        if (i, j) not in oplcd:
                            gi[i][j] = sqc
                    for (i, j) in oplcd:
                        go[i][j] = col
                    for (i, j) in inobjplcd:
                        gi[i][j] = col
        if succ == 0:
            continue
        nremobjs = _unifint(diff_lb, diff_ub, (0, len(inds) // 25))
        succ, tr, maxtr = 0, 0, 10 * nremobjs
        while tr < maxtr and succ < nremobjs:
            tr += 1
            oh = random.randint(1, 4)
            ow = random.randint(1, 4)
            bounds = {(i, j) for i in range(oh) for j in range(ow)}
            obj = {random.choice(sorted(bounds))}
            ncells = random.randint(1, oh * ow)
            for _ in range(ncells - 1):
                nb = set()
                for c in obj:
                    nb |= _dneighbors(c)
                obj.add(random.choice(sorted((bounds - obj) & nb)))
            obj = _normalize(obj)
            if obj in forbidden:
                continue
            cands = [ij for ij in inds if ij[0] <= h - oh and ij[1] <= w - ow]
            if not cands:
                continue
            loc = random.choice(sorted(cands))
            plcd = {(i + loc[0], j + loc[1]) for i, j in obj}
            if plcd.issubset(inds):
                succ += 1
                nb = set()
                for c in plcd:
                    nb |= _dneighbors(c)
                inds = (inds - plcd) - nb
                col = random.choice(remcols)
                for (i, j) in plcd:
                    gi[i][j] = col
                    go[i][j] = col
        return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape

    # background: the canvas colour shared by every input of the episode
    cnt = Counter(I.flatten().tolist())
    if examples:
        for ex in examples:
            cnt.update(np.asarray(ex[0], dtype=int).flatten().tolist())
    bgc = cnt.most_common(1)[0][0]

    def find_holes(G):
        G = np.asarray(G, dtype=int)
        gh, gw = G.shape
        seen = set()
        out = []
        for r in range(gh):
            for c in range(gw):
                if (r, c) in seen or G[r, c] != bgc:
                    continue
                stack = [(r, c)]
                seen.add((r, c))
                cells = []
                while stack:
                    a, b = stack.pop()
                    cells.append((a, b))
                    for na, nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= na < gh and 0 <= nb < gw and (na, nb) not in seen and G[na, nb] == bgc:
                            seen.add((na, nb))
                            stack.append((na, nb))
                if any(a in (0, gh - 1) or b in (0, gw - 1) for a, b in cells):
                    continue
                cs = set(cells)
                ring = set()
                for a, b in cells:
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            if (a + da, b + db) not in cs:
                                ring.add(int(G[a + da, b + db]))
                if len(ring) == 1:  # a frame hole is wrapped entirely by one colour
                    out.append((sorted(cells), ring.pop()))
        return out

    def pieces(G):
        G = np.asarray(G, dtype=int)
        gh, gw = G.shape
        seen = set()
        out = []
        for r in range(gh):
            for c in range(gw):
                if (r, c) in seen or G[r, c] == bgc:
                    continue
                col = G[r, c]
                stack = [(r, c)]
                seen.add((r, c))
                cells = []
                while stack:
                    a, b = stack.pop()
                    cells.append((a, b))
                    for na, nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= na < gh and 0 <= nb < gw and (na, nb) not in seen and G[na, nb] == col:
                            seen.add((na, nb))
                            stack.append((na, nb))
                out.append((int(col), sorted(cells)))
        return out

    # frame colour: read from the demonstrations (colour wrapping the holes that get filled)
    fc_votes = Counter()
    if examples:
        for ei, eo in examples:
            ei = np.asarray(ei, dtype=int)
            eo = np.asarray(eo, dtype=int)
            if ei.shape != eo.shape:
                continue
            for cells, rc in find_holes(ei):
                if any(eo[a, b] != bgc for a, b in cells):
                    fc_votes[rc] += 1
    holes = find_holes(I)
    if not holes:
        return [34], [[0, 0, hi - 1, wi - 1]]
    if fc_votes:
        frame_col = fc_votes.most_common(1)[0][0]
    else:
        frame_col = Counter(rc for _, rc in holes).most_common(1)[0][0]
    holes = [cells for cells, rc in holes if rc == frame_col]

    # candidate pieces: single-colour shapes that are not part of the frames
    objs = [o for o in pieces(I) if o[0] != frame_col]

    ops, sels = [], []
    used = set()
    for cells in holes:
        shape = _normalize(cells)
        match = None
        for k, (col, oc) in enumerate(objs):
            if k not in used and _normalize(oc) == shape:
                match = k
                break
        if match is None:
            continue
        used.add(match)
        col, oc = objs[match]
        # the piece lands in the frame's hole: flood the hole with the piece's colour
        hr, hc = cells[0]
        ops.append(10 + col); sels.append([hr, hc, 0, 0])
        # and leaves its original spot: flood the piece itself back to background
        sr, sc = oc[0]
        ops.append(10 + bgc); sels.append([sr, sc, 0, 0])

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
                        f"num_examples+1 ({num_examples + 1}) for task 228f6490"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 228f6490"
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
                                f"for task 228f6490"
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
                    f"Failed to build a complete episode for task 228f6490 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"228f6490-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
