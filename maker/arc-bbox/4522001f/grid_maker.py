"""
ARC Task: 4522001f (RE-ARC) — LLM-generated grid_maker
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

ROTS = ["id", "r90", "r180", "r270"]

def sample_colors(num_examples=None) -> dict:
    bgc, sqc, dotc = random.sample(range(10), 3)
    n_ex = num_examples if num_examples else 3
    if n_ex >= len(ROTS):
        ex = list(ROTS) + [random.choice(ROTS) for _ in range(n_ex - len(ROTS))]
        random.shuffle(ex)
    else:
        ex = random.sample(ROTS, n_ex)
    plan = [{"rot": r} for r in ex]
    plan.append({"rot": random.choice(ex)})
    return {"bgc": bgc, "sqc": sqc, "dotc": dotc, "instance_plan": plan}

def generate(diff_lb, diff_ub, max_h, max_w, bgc, sqc, dotc, rot=None) -> dict:
    def unifint(lb, ub, rng):
        a, b = rng
        if b < a:
            b = a
        lo = a + int(round((b - a) * lb)); hi = a + int(round((b - a) * ub))
        return random.randint(min(lo, hi), max(lo, hi))
    if rot is None:
        rot = random.choice(ROTS)
    h = unifint(diff_lb, diff_ub, (3, max(3, min(10, max_h // 3))))
    w = unifint(diff_lb, diff_ub, (3, max(3, min(10, max_w // 3))))
    gi = np.full((h, w), bgc, dtype=int)
    go = np.full((3 * h, 3 * w), bgc, dtype=int)
    def place(i, j):
        gi[i, j] = sqc; gi[i, j + 1] = sqc; gi[i + 1, j] = sqc; gi[i + 1, j + 1] = dotc
        go[i:i + 4, j:j + 4] = sqc
        go[i + 4:i + 8, j + 4:j + 8] = sqc
    def dn(cells):
        s = set()
        for (r, c) in cells:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                s.add((r + dr, c + dc))
        return s
    loci = random.randint(0, min(h - 2, 3 * h - 8))
    locj = random.randint(0, min(w - 2, 3 * w - 8))
    place(loci, locj)
    pc = {(loci + a, locj + b) for a in (0, 1) for b in (0, 1)}
    iinds = {(r, c) for r in range(h) for c in range(w) if gi[r, c] == bgc} - dn(pc)
    noccs = unifint(diff_lb, diff_ub, (0, (h * w) // 9))
    succ = 0; tr = 0
    while tr < 10 * noccs and succ < noccs:
        tr += 1
        cands = [ij for ij in iinds if ij[0] <= h - 2 and ij[1] <= w - 2]
        if not cands:
            break
        i, j = random.choice(sorted(cands))
        pc = {(i + a, j + b) for a in (0, 1) for b in (0, 1)}
        if pc.issubset(iinds):
            succ += 1
            iinds = (iinds - pc) - dn(pc)
            place(i, j)
    k = {"id": 0, "r90": 3, "r180": 2, "r270": 1}[rot]
    gi = np.rot90(gi, k); go = np.rot90(go, k)
    return {"input": gi.tolist(), "output": go.tolist()}

def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape
    cnt = Counter(I.flatten().tolist())
    if examples:
        for ei, _ in examples:
            cnt.update(np.asarray(ei, dtype=int).flatten().tolist())
    bgc = cnt.most_common(1)[0][0]
    # find 2x2 pieces (4-connected non-bg components)
    seen = set(); pieces = []
    for r in range(H):
        for c in range(W):
            if I[r, c] == bgc or (r, c) in seen:
                continue
            stack = [(r, c)]; seen.add((r, c)); comp = []
            while stack:
                y, x = stack.pop(); comp.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and (ny, nx) not in seen and I[ny, nx] != bgc:
                        seen.add((ny, nx)); stack.append((ny, nx))
            pieces.append(comp)
    infos = []
    for comp in pieces:
        a = min(y for y, _ in comp); b = min(x for _, x in comp)
        cc = Counter(int(I[y, x]) for y, x in comp)
        sqc = cc.most_common(1)[0][0]
        dot = [(y, x) for y, x in comp if I[y, x] != sqc][0]
        infos.append((a, b, dot[0] - a, dot[1] - b, sqc))
    HO, WO = 3 * H, 3 * W
    ops, sels = [], []
    grid = np.zeros((HO, WO), dtype=int); grid[:H, :W] = I
    # 1. enlarge canvas to 3x
    ops.append(33); sels.append([0, 0, HO - 1, WO - 1])
    # 2. lay background over the whole new canvas (full rectangle intended)
    if np.any(grid != bgc):
        ops.append(bgc); sels.append([0, 0, HO - 1, WO - 1]); grid[:, :] = bgc
    # 3. two 4x4 squares per piece, extending toward its dot (full rectangles intended)
    infos.sort(key=lambda t: (t[0], t[1]))
    for (a, b, dr, dc, sqc) in infos:
        ap = a + 2 * H * (1 - dr); bp = b + 2 * W * (1 - dc)
        r1 = ap if dr == 1 else ap - 2
        c1 = bp if dc == 1 else bp - 2
        sr = 4 if dr == 1 else -4; sc = 4 if dc == 1 else -4
        for (rr, cc0) in ((r1, c1), (r1 + sr, c1 + sc)):
            y0, y1 = max(rr, 0), min(rr + 3, HO - 1)
            x0, x1 = max(cc0, 0), min(cc0 + 3, WO - 1)
            if y0 > y1 or x0 > x1:
                continue
            if np.all(grid[y0:y1 + 1, x0:x1 + 1] == sqc):
                continue
            ops.append(sqc); sels.append([y0, x0, y1 - y0, x1 - x0])
            grid[y0:y1 + 1, x0:x1 + 1] = sqc
    ops.append(34); sels.append([0, 0, HO - 1, WO - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 4522001f"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 4522001f"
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
                                f"for task 4522001f"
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
                    f"Failed to build a complete episode for task 4522001f "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"4522001f-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
