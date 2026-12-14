"""
ARC Task: 97a05b5b (RE-ARC) — LLM-generated grid_maker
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
    bgc, sqc = random.sample(range(10), 2)
    return {"bgc": bgc, "sqc": sqc}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, sqc=None) -> dict:
    cols = interval(0, 10, 1)
    if bgc is None or sqc is None:
        bgc, sqc = sample(cols, 2)
    h = unifint(diff_lb, diff_ub, (15, max(15, max_h)))
    w = unifint(diff_lb, diff_ub, (15, max(15, max_w)))
    sgh = randint(h//3, h//3*2)
    sgw = randint(w//3, w//3*2)
    remcols = remove(bgc, remove(sqc, cols))
    gi = canvas(bgc, (h, w))
    oh = randint(2, sgh//2)
    ow = randint(2, sgw//2)
    nobjs = unifint(diff_lb, diff_ub, (1, 8))
    objs = set()
    cands = asindices(canvas(-1, (oh, ow)))
    forbidden = set()
    tr = 0
    maxtr = 4 * nobjs
    while len(objs) != nobjs and tr < maxtr:
        tr += 1
        obj = {choice(totuple(cands))}
        ncells = randint(1, oh * ow - 1)
        for k in range(ncells - 1):
            obj.add(choice(totuple((cands - obj) & mapply(neighbors, obj))))
        obj |= choice((dmirror, cmirror, vmirror, hmirror))(obj)
        if len(obj) == height(obj) * width(obj):
            continue
        obj = frozenset(obj)
        objn = normalize(obj)
        if objn not in forbidden:
            objs.add(objn)
        for augmf1 in (identity, dmirror, cmirror, hmirror, vmirror):
            for augmf2 in (identity, dmirror, cmirror, hmirror, vmirror):
                forbidden.add(augmf1(augmf2(objn)))
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    loci = randint(0, h - sgh)
    locj = randint(0, w - sgw)
    bd = backdrop(frozenset({(loci, locj), (loci + sgh - 1, locj + sgw - 1)}))
    gi = fill(gi, sqc, bd)
    go = canvas(sqc, (sgh, sgw))
    goinds = asindices(go)
    giinds = asindices(gi) - shift(goinds, (loci, locj))
    giinds = giinds - mapply(neighbors, shift(goinds, (loci, locj)))
    while succ < nobjs and tr < maxtr and len(objs) > 0:
        tr += 1
        obj = choice(totuple(objs))
        col = choice(remcols)
        subgi = fill(canvas(col, shape(obj)), sqc, obj)
        if len(palette(subgi)) == 1:
            continue
        f1 = choice((identity, dmirror, vmirror, cmirror, hmirror))
        f2 = choice((identity, dmirror, vmirror, cmirror, hmirror))
        f = compose(f1, f2)
        subgo = f(subgi)
        giobj = asobject(subgi)
        goobj = asobject(subgo)
        ohi, owi = shape(giobj)
        oho, owo = shape(goobj)
        gocands = sfilter(goinds, lambda ij: ij[0] <= sgh - oho and ij[1] <= sgw - owo)
        if len(gocands) == 0:
            continue
        goloc = choice(totuple(gocands))
        goplcd = shift(goobj, goloc)
        goplcdi = toindices(goplcd)
        if goplcdi.issubset(goinds):
            gicands = sfilter(giinds, lambda ij: ij[0] <= h - ohi and ij[1] <= owi)
            if len(gicands) == 0:
                continue
            giloc = choice(totuple(gicands))
            giplcd = shift(giobj, giloc)
            giplcdi = toindices(giplcd)
            if giplcdi.issubset(giinds):
                succ += 1
                remcols = remove(col, remcols)
                objs = remove(obj, objs)
                goinds = goinds - goplcdi
                giinds = (giinds - giplcdi) - mapply(neighbors, giplcdi)
                gi = paint(gi, giplcd)
                gi = fill(gi, bgc, sfilter(shift(goplcd, (loci, locj)), lambda cij: cij[0] == sqc))
                go = paint(go, goplcd)
    if succ == 0:
        raise ValueError("no pieces placed")
    # the square's outline must stay readable: no edge row/column made entirely of holes
    sq = np.array(gi)[loci:loci + sgh, locj:locj + sgw] == sqc
    if not (sq[0].any() and sq[-1].any() and sq[:, 0].any() and sq[:, -1].any()):
        raise ValueError("square outline lost")
    # the holes must admit exactly one seating of the pieces (otherwise unlearnable)
    A = _analyse(gi, limit=2)
    if len(A["outs"]) != 1 or not np.array_equal(A["outs"][0], np.array(go)):
        raise ValueError("ambiguous instance")
    return {'input': gi, 'output': go}


# (ARCLE ops, numpy function) for each of the 8 symmetries, cheapest first.
_SYMS = [
    ((), lambda a: a),
    ((26,), lambda a: np.fliplr(a)),
    ((27,), lambda a: np.flipud(a)),
    ((25,), lambda a: np.rot90(a, 3)),
    ((24,), lambda a: np.rot90(a, 1)),
    ((26, 27), lambda a: np.rot90(a, 2)),
    ((25, 26), lambda a: a.T),
    ((25, 27), lambda a: np.rot90(a, 2).T),
]


def _components(mask):
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for r in range(H):
        for c in range(W):
            if mask[r, c] and not seen[r, c]:
                stack = [(r, c)]; seen[r, c] = True; cells = []
                while stack:
                    y, x = stack.pop(); cells.append((y, x))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                                seen[ny, nx] = True; stack.append((ny, nx))
                comps.append(cells)
    return comps


def _analyse(I, limit=1):
    """Find the square, the pieces and up to `limit` distinct ways to seat them."""
    I = np.asarray(I, dtype=int)
    bgc = Counter(I.flatten().tolist()).most_common(1)[0][0]
    comps = _components(I != bgc)
    # the big square may be cut into several one-coloured fragments by its holes;
    # every placed piece carries two colours (its own colour plus the square colour)
    mono = [cp for cp in comps if len(set(int(I[r, c]) for r, c in cp)) == 1]
    multi = [cp for cp in comps if len(set(int(I[r, c]) for r, c in cp)) > 1]
    sqc = int(I[mono[0][0]])
    sqcells = [rc for cp in mono for rc in cp]
    rs = [r for r, _ in sqcells]; cs = [c for _, c in sqcells]
    sr, sc = min(rs), min(cs)
    sgh, sgw = max(rs) - sr + 1, max(cs) - sc + 1
    S = I[sr:sr + sgh, sc:sc + sgw]
    holes = (S == bgc)

    pieces = []
    for comp in multi:
        pr = min(r for r, _ in comp); pc = min(c for _, c in comp)
        ph = max(r for r, _ in comp) - pr + 1; pw = max(c for _, c in comp) - pc + 1
        P = I[pr:pr + ph, pc:pc + pw]
        col = [v for v in set(P.flatten().tolist()) if v != sqc][0]
        pieces.append({"r": pr, "c": pc, "h": ph, "w": pw, "P": P, "col": col})
    pieces.sort(key=lambda p: (p["r"], p["c"]))

    # every placement (symmetry + position) whose sqc cells sit exactly on holes
    for p in pieces:
        cands, seen = [], []
        for sops, f in _SYMS:
            T = f(p["P"])
            if any(np.array_equal(T, x) for x in seen):
                continue
            seen.append(T)
            th, tw = T.shape
            pat = (T == sqc)
            for r in range(sgh - th + 1):
                for c in range(sgw - tw + 1):
                    if np.array_equal(holes[r:r + th, c:c + tw], pat):
                        cands.append((sops, T, r, c))
        p["cands"] = cands

    sols, outs = [], []
    occ = np.zeros((sgh, sgw), dtype=bool)
    cur = [None] * len(pieces)

    def bt(i, used):
        if len(outs) >= limit:
            return
        if i == len(pieces):
            if np.array_equal(used, holes):
                out = np.where(holes, sqc, S)
                for (_, T, r, c) in cur:
                    out[r:r + T.shape[0], c:c + T.shape[1]] = T
                if not any(np.array_equal(out, x) for x in outs):
                    outs.append(out); sols.append(list(cur))
            return
        for cand in pieces[i]["cands"]:
            _, T, r, c = cand
            th, tw = T.shape
            if occ[r:r + th, c:c + tw].any():
                continue
            occ[r:r + th, c:c + tw] = True
            u2 = used.copy(); u2[r:r + th, c:c + tw] |= (T == sqc)
            cur[i] = cand
            bt(i + 1, u2)
            occ[r:r + th, c:c + tw] = False

    bt(0, np.zeros((sgh, sgw), dtype=bool))
    return dict(bgc=bgc, sqc=sqc, sr=sr, sc=sc, sgh=sgh, sgw=sgw,
                pieces=pieces, sols=sols, outs=outs)


def derive_operations(I, O=None, examples=None):
    I = np.asarray(I, dtype=int)
    A = _analyse(I, limit=1)
    assert A["sols"], "no consistent placement"
    sqc, sr, sc, sgh, sgw = A["sqc"], A["sr"], A["sc"], A["sgh"], A["sgw"]
    pieces, choice = A["pieces"], A["sols"][0]

    ops, sels = [], []
    # 1. crop the canvas to the big square (full rectangle intended)
    ops.append(33); sels.append([sr, sc, sgh - 1, sgw - 1])

    # a work strip is needed only to turn a non-square piece sideways
    need = [max(p["h"], p["w"]) for p, ch in zip(pieces, choice)
            if p["h"] != p["w"] and ch[1].shape != p["P"].shape]
    SS = max(need) if need else 0
    if SS:
        # widen the canvas with an empty work strip on the right
        ops.append(33); sels.append([0, 0, sgh - 1, sgw + SS - 1])
    scratch_dirty = False

    for p, (sops, T, r, c) in zip(pieces, choice):
        ph, pw = p["h"], p["w"]
        th, tw = T.shape
        has_zero = (sqc == 0 or p["col"] == 0)
        if has_zero:
            # clear the destination rectangle so pasted 0-cells read correctly
            ops.append(0); sels.append([r, c, th - 1, tw - 1])
        if p["h"] == p["w"] or T.shape == p["P"].shape:
            # copy piece from input, paste onto its holes, reorient in place
            ops.append(28); sels.append([p["r"], p["c"], ph - 1, pw - 1])
            ops.append(30); sels.append([r, c, 0, 0])
            for op in sops:
                ops.append(op); sels.append([r, c, th - 1, tw - 1])
        else:
            n = max(ph, pw)
            x0 = sgw
            if scratch_dirty:
                ops.append(0); sels.append([0, x0, SS - 1, SS - 1])
            ops.append(28); sels.append([p["r"], p["c"], ph - 1, pw - 1])
            ops.append(30); sels.append([0, x0, 0, 0])
            # turn it inside an n x n square of the empty strip
            A0 = np.zeros((n, n), dtype=int); A0[:ph, :pw] = p["P"]
            A1 = np.rot90(A0, 3 if sops[0] == 25 else 1)
            if not np.array_equal(A0, A1):
                ops.append(sops[0]); sels.append([0, x0, n - 1, n - 1])
            if sops[0] == 25:
                br, bc = 0, x0 + n - ph
            else:
                br, bc = n - pw, x0
            B = A1[br:br + pw, bc - x0:bc - x0 + ph]
            for op in sops[1:]:
                B2 = np.fliplr(B) if op == 26 else np.flipud(B)
                if not np.array_equal(B, B2):
                    ops.append(op); sels.append([br, bc, pw - 1, ph - 1])
                B = B2
            # bring the turned piece onto its holes
            ops.append(29); sels.append([br, bc, pw - 1, ph - 1])
            ops.append(30); sels.append([r, c, 0, 0])
            scratch_dirty = True

    if SS:
        # drop the work strip
        ops.append(33); sels.append([0, 0, sgh - 1, sgw - 1])
    ops.append(34); sels.append([0, 0, sgh - 1, sgw - 1])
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
                        f"num_examples+1 ({num_examples + 1}) for task 97a05b5b"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 97a05b5b"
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
                                f"for task 97a05b5b"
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
                    f"Failed to build a complete episode for task 97a05b5b "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"97a05b5b-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
