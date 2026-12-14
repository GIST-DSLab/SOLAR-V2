"""
ARC Task: db93a21d (RE-ARC) — LLM-generated grid_maker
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
    cols = [c for c in range(10) if c not in (1, 3)]
    bgc, fgc = random.sample(cols, 2)
    return {"bgc": bgc, "fgc": fgc}

def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, fgc=None) -> dict:
    from dsl import (canvas, asindices, totuple, sfilter, backdrop, fill,
                     ofcolor, mapply, rbind, shoot, connect, lrcorner, llcorner)
    def unifint(lb, ub, bounds):
        a, b = bounds
        d = random.uniform(lb, ub)
        return min(max(a, round(a + (b - a) * d)), b)
    if bgc is None or fgc is None:
        cols = [c for c in range(10) if c not in (1, 3)]
        bgc, fgc = random.sample(cols, 2)
    h = unifint(diff_lb, diff_ub, (12, max(12, min(31, max_h + 1))))
    w = unifint(diff_lb, diff_ub, (12, max(12, min(32, max_w + 2))))
    num = unifint(diff_lb, diff_ub, (1, (h * w) // 25))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    indss = asindices(gi)
    maxtrials = 4 * num
    tr = 0
    succ = 0
    while succ < num and tr <= maxtrials:
        if len(indss) == 0:
            break
        oh = random.randint(1, h // 4)
        ow = oh
        fullh = 4 * oh
        fullw = 4 * ow
        subs = totuple(sfilter(indss, lambda ij: ij[0] < h - fullh and ij[1] < w - fullw))
        if len(subs) == 0:
            tr += 1
            continue
        loci, locj = random.choice(subs)
        bigobj = backdrop(frozenset({(loci, locj), (loci + fullh - 1, locj + fullw - 1)}))
        smallobj = backdrop(frozenset({(loci + oh, locj + ow), (loci + fullh - 1 - oh, locj + fullw - 1 - ow)}))
        if bigobj.issubset(indss | ofcolor(go, 3)):
            gi = fill(gi, fgc, smallobj)
            go = fill(go, 3, bigobj)
            go = fill(go, fgc, smallobj)
            strp = mapply(rbind(shoot, (1, 0)), connect(lrcorner(smallobj), llcorner(smallobj)))
            go = fill(go, 1, ofcolor(go, bgc) & strp)
            succ += 1
            indss = indss - bigobj
        tr += 1
    gi = gi[1:]
    go = go[1:]
    gi = tuple(r[1:-1] for r in gi)
    go = tuple(r[1:-1] for r in go)
    return {'input': gi, 'output': go}

def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    if examples:
        cnt = Counter()
        for ei, _ in examples:
            cnt.update(np.asarray(ei, dtype=int).flatten().tolist())
        cand = cnt.most_common(1)[0][0]
        if cand in I:
            bgc = cand
    isfg = (I != bgc)

    # square objects = 4-connected components of non-background cells
    # (generator guarantees squares never touch, even diagonally)
    seen = np.zeros_like(isfg)
    squares = []
    for r in range(H):
        for c in range(W):
            if isfg[r, c] and not seen[r, c]:
                stack = [(r, c)]; seen[r, c] = True; cells = []
                while stack:
                    a, b = stack.pop(); cells.append((a, b))
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        x, y = a + da, b + db
                        if 0 <= x < H and 0 <= y < W and isfg[x, y] and not seen[x, y]:
                            seen[x, y] = True; stack.append((x, y))
                rs = [p[0] for p in cells]; cs = [p[1] for p in cells]
                squares.append((min(rs), min(cs), max(rs), max(cs)))
    squares.sort()

    G = I.copy()
    ops, sels = [], []

    def rects_of(mask):
        # row runs merged across consecutive rows with identical spans
        runs = {}
        for r in range(mask.shape[0]):
            c = 0
            while c < mask.shape[1]:
                if mask[r, c]:
                    c2 = c
                    while c2 + 1 < mask.shape[1] and mask[r, c2 + 1]:
                        c2 += 1
                    runs.setdefault(r, []).append((c, c2))
                    c = c2 + 1
                else:
                    c += 1
        out = []
        open_ = {}
        for r in range(mask.shape[0]):
            cur = runs.get(r, [])
            new_open = {}
            for span in cur:
                if span in open_:
                    new_open[span] = open_[span]
                else:
                    new_open[span] = r
            for span, r0 in open_.items():
                if span not in new_open:
                    out.append((r0, span[0], r - 1, span[1]))
            open_ = new_open
        for span, r0 in open_.items():
            out.append((r0, span[0], mask.shape[0] - 1, span[1]))
        return out

    def paint(color, region, paintable):
        # region (r0,c0,r1,c1) clipped to grid; paint its still-background cells
        # as full rectangles (each rectangle covers only cells it changes)
        r0, c0, r1, c1 = max(region[0], 0), max(region[1], 0), min(region[2], H - 1), min(region[3], W - 1)
        if r0 > r1 or c0 > c1:
            return
        mask = np.zeros((H, W), dtype=bool)
        mask[r0:r1 + 1, c0:c1 + 1] = paintable[r0:r1 + 1, c0:c1 + 1]
        for (a, b, a2, b2) in sorted(rects_of(mask)):
            blk = G[a:a2 + 1, b:b2 + 1]
            if np.any(blk != color):
                ops.append(color); sels.append([a, b, a2 - a, b2 - b])
                G[a:a2 + 1, b:b2 + 1] = color

    # 1) halo of width side/2 around every square, painted 3 over background only
    for (r0, c0, r1, c1) in squares:
        k = (r1 - r0 + 1) // 2
        bands = [
            (r0 - k, c0 - k, r0 - 1, c1 + k),   # top band
            (r0, c0 - k, r1, c0 - 1),           # left band
            (r0, c1 + 1, r1, c1 + k),           # right band
            (r1 + 1, c0 - k, r1 + k, c1 + k),   # bottom band
        ]
        for band in bands:
            paint(3, band, G == bgc)

    # 2) vertical strip of 1 below every square, only over still-background cells
    for (r0, c0, r1, c1) in squares:
        paint(1, (r1 + 1, c0, H - 1, c1), G == bgc)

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
                        f"num_examples+1 ({num_examples + 1}) for task db93a21d"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task db93a21d"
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
                                f"for task db93a21d"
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
                    f"Failed to build a complete episode for task db93a21d "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"db93a21d-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
