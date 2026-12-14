"""
ARC Task: 29ec7d0e (RE-ARC) — LLM-generated grid_maker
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
from collections import deque
from dsl import *
from utils import *


def sample_colors(num_examples=None) -> dict:
    cols = list(range(10))
    bgc, noisec = random.sample(cols, 2)
    remcols = [c for c in cols if c != noisec]
    numc = random.randint(2, 9)
    ccols = random.sample(remcols, numc)
    return {"bgc": bgc, "noisec": noisec, "ccols": ccols}


def generate(diff_lb, diff_ub, max_h, max_w, bgc=None, noisec=None, ccols=None) -> dict:
    cols = interval(0, 10, 1)
    max_h = max(10, min(30, max_h))
    max_w = max(10, min(30, max_w))
    h = unifint(diff_lb, diff_ub, (10, max_h))
    w = unifint(diff_lb, diff_ub, (10, max_w))
    hp = unifint(diff_lb, diff_ub, (2, h // 2 - 1))
    wp = unifint(diff_lb, diff_ub, (2, w // 2 - 1))
    pinds = asindices(canvas(-1, (hp, wp)))
    if bgc is None or noisec is None:
        bgc, noisec = sample(cols, 2)
    if ccols is None:
        remcols = remove(noisec, cols)
        numc = unifint(diff_lb, diff_ub, (2, 9))
        ccols = sample(remcols, numc)
    ccols = list(ccols)
    pobj = frozenset({(choice(ccols), ij) for ij in pinds})
    go = canvas(bgc, (h, w))
    locs = set()
    for a in range(h // hp + 1):
        for b in range(w // wp + 1):
            loci = (a + 1) + hp * a
            locj = (b + 1) + wp * b
            locs.add((loci, locj))
            go = paint(go, shift(pobj, (loci, locj)))
    numpatches = unifint(diff_lb, diff_ub, (1, (h * w) // 20))
    gi = tuple(e for e in go)
    places = apply(lbind(shift, pinds), locs)
    succ = 0
    tr = 0
    maxtr = 5 * numpatches
    while succ < numpatches and tr < maxtr:
        tr += 1
        ph = randint(2, 6)
        pw = randint(2, 6)
        loci = randint(0, h - ph)
        locj = randint(0, w - pw)
        ptch = backdrop(frozenset({(loci, locj), (loci + ph - 1, locj + pw - 1)}))
        gi2 = fill(gi, noisec, ptch)
        if pobj in apply(normalize, apply(rbind(toobject, gi2), places)):
            if len(sfilter(gi2, lambda r: noisec not in r)) >= 2 and len(sfilter(dmirror(gi2), lambda r: noisec not in r)) >= 2:
                succ += 1
                gi = gi2
    # every lattice position must stay visible somewhere, else the pattern is unrecoverable
    seenres = {((i % (hp + 1)), (j % (wp + 1))) for i in range(h) for j in range(w) if gi[i][j] != noisec}
    if gi == go or len(seenres) < (hp + 1) * (wp + 1):
        return generate(diff_lb, diff_ub, max_h, max_w, bgc=bgc, noisec=noisec, ccols=ccols)
    rotf = choice((identity, rot90, rot180, rot270))
    gi = rotf(gi)
    go = rotf(go)
    return {"input": gi, "output": go}


def derive_operations(I, O, examples=None):
    I = np.asarray(I, dtype=int)
    H, W = I.shape

    def ncomp(col):
        seen = np.zeros((H, W), bool)
        n = 0
        for r in range(H):
            for c in range(W):
                if I[r, c] == col and not seen[r, c]:
                    n += 1
                    dq = deque([(r, c)]); seen[r, c] = True
                    while dq:
                        a, b = dq.popleft()
                        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            x, y = a + da, b + db
                            if 0 <= x < H and 0 <= y < W and not seen[x, y] and I[x, y] == col:
                                seen[x, y] = True; dq.append((x, y))
        return n

    # fallback (task verifier's definition): fewest univalued 4-components, tie -> fewest cells
    def _structural_noise(I, pal):
        cnt = {c: ncomp(c) for c in pal}
        mn = min(cnt.values())
        cands = [c for c in pal if cnt[c] == mn]
        return min(cands, key=lambda c: int((I == c).sum()))

    pal = sorted(set(I.flatten().tolist()))
    noisec = None
    if examples:
        # the noise colour is the one that appears in demo inputs but never in demo outputs
        cand = None
        for ei, eo in examples:
            ei = np.asarray(ei); eo = np.asarray(eo)
            s = set(ei.flatten().tolist()) - set(eo.flatten().tolist())
            cand = s if cand is None else (cand & s if cand & s else cand)
        if cand:
            inI = [c for c in cand if c in pal]
            if len(inI) == 1:
                noisec = inI[0]
    if noisec is None:
        noisec = _structural_noise(I, pal)
    known = I != noisec

    # --- periods of the clean pattern
    def period(A, K):
        h, w = A.shape
        for p in range(1, w):
            a, b = A[:, :w - p], A[:, p:]
            ka, kb = K[:, :w - p], K[:, p:]
            m = ka & kb
            if np.all(a[m] == b[m]):
                return p
        return w
    pc = period(I, known)
    pr = period(I.T, known.T)

    # residue -> value of the periodic pattern (read from clean cells of I)
    resv = {}
    for r in range(H):
        for c in range(W):
            if known[r, c]:
                resv[(r % pr, c % pc)] = int(I[r, c])

    G = I.copy()
    ops, sels = [], []

    def clean_src(r0, c0, h, w):
        best = None
        for k in range(-(H // pr) - 1, H // pr + 2):
            for m in range(-(W // pc) - 1, W // pc + 2):
                if k == 0 and m == 0:
                    continue
                sr, sc = r0 + k * pr, c0 + m * pc
                if sr < 0 or sc < 0 or sr + h > H or sc + w > W:
                    continue
                if not known[sr:sr + h, sc:sc + w].all():
                    continue
                d = abs(k) + abs(m)
                if best is None or d < best[0]:
                    best = (d, sr, sc)
        return best

    def fix_rect(r0, c0, h, w):
        if not (G[r0:r0 + h, c0:c0 + w] == noisec).any():
            return
        src = clean_src(r0, c0, h, w)
        if src is not None:
            _, sr, sc = src
            patch = I[sr:sr + h, sc:sc + w]
            new = G.copy()
            region = new[r0:r0 + h, c0:c0 + w]
            region[patch != 0] = patch[patch != 0]
            if np.array_equal(new, G):
                return
            ops.append(28); sels.append([sr, sc, h - 1, w - 1])   # CopyI a clean, lattice-aligned copy (full rectangle intended)
            ops.append(30); sels.append([r0, c0, 0, 0])           # Paste over the noisy patch
            G[:, :] = new
            return
        if h == 1 and w == 1:
            v = resv.get((r0 % pr, c0 % pc))
            if v is not None and G[r0, c0] != v:
                ops.append(v); sels.append([r0, c0, 0, 0])
                G[r0, c0] = v
            return
        if h >= w:
            hh = h // 2
            fix_rect(r0, c0, hh, w); fix_rect(r0 + hh, c0, h - hh, w)
        else:
            ww = w // 2
            fix_rect(r0, c0, h, ww); fix_rect(r0, c0 + ww, h, w - ww)

    # noise components (4-connected), each repaired by its bounding box
    seen = np.zeros((H, W), bool)
    comps = []
    for r in range(H):
        for c in range(W):
            if I[r, c] == noisec and not seen[r, c]:
                cells = []
                dq = deque([(r, c)]); seen[r, c] = True
                while dq:
                    a, b = dq.popleft(); cells.append((a, b))
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        x, y = a + da, b + db
                        if 0 <= x < H and 0 <= y < W and not seen[x, y] and I[x, y] == noisec:
                            seen[x, y] = True; dq.append((x, y))
                comps.append(cells)
    for cells in comps:
        rs = [p[0] for p in cells]; cs = [p[1] for p in cells]
        r0, c0 = min(rs), min(cs)
        fix_rect(r0, c0, max(rs) - r0 + 1, max(cs) - c0 + 1)

    # zero-valued pattern cells are transparent to Paste: paint them explicitly
    for r in range(H):
        for c in range(W):
            if G[r, c] == noisec:
                v = resv.get((r % pr, c % pc))
                if v is not None and v != noisec:
                    ops.append(v); sels.append([r, c, 0, 0])
                    G[r, c] = v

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
                        f"num_examples+1 ({num_examples + 1}) for task 29ec7d0e"
                    )
                if instance_plan is not None:
                    if len(instance_plan) != num_examples + 1:
                        raise ValueError(
                            f"instance_plan length {len(instance_plan)} != "
                            f"num_examples+1 ({num_examples + 1}) for task 29ec7d0e"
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
                                f"for task 29ec7d0e"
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
                    f"Failed to build a complete episode for task 29ec7d0e "
                    f"after 5 attempts"
                )

            dataset.append((ex_in, ex_out, pr_in, pr_out, {
                "id":         f"29ec7d0e-rearc-llm_{_sn + 1}",
                "concept":    "RE-ARC LLM",
                "operations": ops,
                "selections": sels,
            }))

        return dataset
