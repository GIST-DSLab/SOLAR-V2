"""
ARC Task: 4938f0c2 (RE-ARC) — LLM-generated grid_maker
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
    rem = [c for c in cols if c != bgc]
    cc = random.choice(rem)
    rem = [c for c in rem if c != cc]
    objc = random.choice(rem)
    return {"bgc": bgc, "cc": cc, "objc": objc}

def generate(diff_lb, diff_ub, max_h, max_w, bgc, cc, objc) -> dict:
    def unif(a, b):
        d = random.uniform(diff_lb, diff_ub)
        return min(max(a, round(a + (b - a) * d)), b)
    h = unif(10, max(10, max_h + 1))
    w = unif(10, max(10, max_w + 1))
    oh = unif(2, (h - 3) // 2)
    ow = unif(2, (w - 3) // 2)
    sg = np.full((oh, ow), bgc, dtype=int)
    locc = (oh - 1, ow - 1)
    sg[locc] = cc
    reminds = [(i, j) for i in range(oh) for j in range(ow) if (i, j) != locc]
    hi_n = max(1, int((2 / 3) * oh * ow))
    def pick():
        n = unif(1, hi_n)
        return n, random.sample(reminds, n)
    ncells, cells = pick()
    def shp(cs):
        rs = [r for r, _ in cs]; cs2 = [c for _, c in cs]
        return (max(rs) - min(rs) + 1, max(cs2) - min(cs2) + 1)
    while ncells == 4 and shp(cells) == (2, 2):
        ncells, cells = pick()
    for (i, j) in cells:
        sg[i, j] = objc
    G1 = sg; G2 = sg[:, ::-1]; G3 = sg[::-1, :]; G4 = sg[::-1, ::-1]
    GG = np.full((2 * oh + 1, 2 * ow + 1), bgc, dtype=int)
    GG[:oh, :ow] = G1; GG[:oh, ow + 1:] = G2
    GG[oh + 1:, :ow] = G3; GG[oh + 1:, ow + 1:] = G4
    GG[oh, ow] = cc
    loci = random.randint(0, h - 2 * oh - 1)
    locj = random.randint(0, w - 2 * ow - 1)
    go = np.full((h, w), bgc, dtype=int)
    go[loci:loci + 2 * oh + 1, locj:locj + 2 * ow + 1] = GG
    gi = np.full((h, w), bgc, dtype=int)
    gi[loci:loci + oh, locj:locj + ow] = sg
    gi[go == cc] = cc
    k = random.choice([0, 1, 2, 3])
    gi = np.rot90(gi, k); go = np.rot90(go, k)
    pos = np.argwhere(gi == cc)
    ci = (pos[:, 0].min() + pos[:, 0].max()) // 2
    cj = (pos[:, 1].min() + pos[:, 1].max()) // 2
    gi = np.delete(np.delete(gi, ci, axis=0), cj, axis=1)
    go = np.delete(np.delete(go, ci, axis=0), cj, axis=1)
    return {"input": gi.tolist(), "output": go.tolist()}

def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    hi, wi = I.shape
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    colors = [int(c) for c in np.unique(I) if c != bgc]
    cc = None
    for col in colors:
        p = np.argwhere(I == col)
        if len(p) == 4 and np.ptp(p[:, 0]) == 1 and np.ptp(p[:, 1]) == 1:
            cc = col
    objc = [c for c in colors if c != cc][0]
    sq = np.argwhere(I == cc)
    r0, c0 = int(sq[:, 0].min()), int(sq[:, 1].min())
    obj = np.argwhere(I == objc)
    top = obj[:, 0].max() <= r0
    left = obj[:, 1].max() <= c0
    if top:
        sr = r0; qr0, qr1 = int(obj[:, 0].min()), r0
    else:
        sr = r0 + 1; qr0, qr1 = r0 + 1, int(obj[:, 0].max())
    if left:
        sc = c0; qc0, qc1 = int(obj[:, 1].min()), c0
    else:
        sc = c0 + 1; qc0, qc1 = c0 + 1, int(obj[:, 1].max())
    qh, qw = qr1 - qr0 + 1, qc1 - qc0 + 1
    mr = lambda r: 2 * r0 + 1 - r
    mc = lambda c: 2 * c0 + 1 - c
    mr0 = min(mr(qr0), mr(qr1)); mc0 = min(mc(qc0), mc(qc1))
    dests = [("H", qr0, mc0), ("V", mr0, qc0), ("HV", mr0, mc0)]
    ops, sels = [], []
    if bgc == 0:
        # whole symmetric block around the 2x2 marker (background included)
        br0, bc0 = min(qr0, mr0), min(qc0, mc0)
        B = [br0, bc0, 2 * qh - 1, 2 * qw - 1]
        ops += [28, 26, 30]; sels += [B, B, [br0, bc0, 0, 0]]   # mirror left<->right, restore original
        ops += [29, 27, 30]; sels += [B, B, [br0, bc0, 0, 0]]   # mirror up<->down, restore top
    elif objc == 0:
        # 0 cannot be copied: paint mirrored object cells directly, quadrant by quadrant
        cells = [(int(r), int(c)) for r, c in obj]
        for kind, _, _ in dests:
            tgt = sorted((mr(r) if "V" in kind else r, mc(c) if "H" in kind else c) for r, c in cells)
            for (r, c) in tgt:
                ops.append(0); sels.append([r, c, 0, 0])
    else:
        g = I.copy()
        clip = I[qr0:qr1 + 1, qc0:qc1 + 1].copy()
        ops.append(28); sels.append([qr0, qc0, qh - 1, qw - 1])  # copy whole quadrant rectangle
        for kind, dr, dc in dests:
            sub = g[dr:dr + qh, dc:dc + qw]
            m = clip != 0
            sub[m] = clip[m]
            ops.append(30); sels.append([dr, dc, 0, 0])
            rect = [dr, dc, qh - 1, qw - 1]
            if kind == "HV" and (sub[::-1, ::-1] == sub).all():
                kind = "-"   # half-turn would bring the block back to this very state
            if "H" in kind and qw > 1:
                f = sub[:, ::-1].copy()
                if not (f == sub).all():
                    sub[:, :] = f
                    ops.append(26); sels.append(rect)
            if "V" in kind and qh > 1:
                f = sub[::-1, :].copy()
                if not (f == sub).all():
                    sub[:, :] = f
                    ops.append(27); sels.append(rect)
            # the marker cell inside this mirrored quadrant must stay the marker colour
            fr = mr(sr) if dr != qr0 else sr
            fc = mc(sc) if dc != qc0 else sc
            if g[fr, fc] != cc:
                g[fr, fc] = cc
                ops.append(cc); sels.append([fr, fc, 0, 0])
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
                        f"num_examples+1 ({num_examples + 1}) for task 4938f0c2"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 4938f0c2"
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
                                f"for task 4938f0c2"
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
                    f"Failed to build a complete episode for task 4938f0c2 "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"4938f0c2-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
