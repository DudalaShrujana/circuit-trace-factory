#!/usr/bin/env python3
"""CircuitTrace-Eval task factory.

seed -> random logic circuit -> ground truth computed in memory (two independent
evaluators) -> schematic PNG -> verified JSON questions.

    python src/generator.py --seed 42 --count 5 --out outputs/dataset
"""
import argparse
import itertools
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

GATES = {
    "AND": lambda a, b: a & b,
    "OR": lambda a, b: a | b,
    "XOR": lambda a, b: a ^ b,
    "NAND": lambda a, b: 1 - (a & b),
}

# cross = allowed range of wire crossovers (measured from the real geometry)
TIERS = {
    "easy": dict(gates=2, inputs=3, cross=(0, 0), rotate=False, noise=False),
    "medium": dict(gates=4, inputs=4, cross=(1, 2), rotate=True, noise=False),
    "hard": dict(gates=6, inputs=5, cross=(2, 4), rotate=True, noise=True),
}

COL_W, GATE_W, GATE_H, PIN, IN_OUT = 2.3, 1.0, 0.6, 0.15, 0.35


# ---------------------------------------------------------------- circuit ----
def build_netlist(rng, n_gates, n_in):
    """Random DAG. Every input and every gate output must be used."""
    inputs = [chr(65 + i) for i in range(n_in)]
    gates, used = [], set()
    for g in range(n_gates):
        pool = inputs + [x["id"] for x in gates]
        unused = [s for s in pool if s not in used]
        rng.shuffle(unused)
        if len(unused) >= 2:
            ins = unused[:2]
        else:
            others = [s for s in pool if s not in unused]
            ins = unused + rng.sample(others, 2 - len(unused))
        used.update(ins)
        gates.append({"id": f"G{g + 1}", "type": rng.choice(list(GATES)), "in": ins})
    dangling = [s for s in inputs + [x["id"] for x in gates[:-1]] if s not in used]
    if dangling:
        return None
    return {"inputs": inputs, "gates": gates, "output": gates[-1]["id"]}


def run(net, vals):
    """Evaluator 1: forward pass in topological order. Returns all signals."""
    sig = dict(vals)
    for g in net["gates"]:
        a, b = (sig[s] for s in g["in"])
        sig[g["id"]] = GATES[g["type"]](a, b)
    return sig


def run_rec(net, vals):
    """Evaluator 2: independent recursive evaluation of the output only."""
    by = {g["id"]: g for g in net["gates"]}

    def f(s):
        if s in vals:
            return vals[s]
        a, b = (f(x) for x in by[s]["in"])
        return GATES[by[s]["type"]](a, b)

    return f(net["output"])


def all_vectors(net):
    return [dict(zip(net["inputs"], bits)) for bits in itertools.product((0, 1), repeat=len(net["inputs"]))]


def all_inputs_matter(net):
    out = lambda v: run(net, v)[net["output"]]
    return all(any(out(v) != out({**v, i: 1 - v[i]}) for v in all_vectors(net)) for i in net["inputs"])


def has_both_flip_outcomes(net):
    """Need at least one flip that changes OUT and one that does not, so answers can be balanced."""
    out = lambda v: run(net, v)[net["output"]]
    res = {out(v) != out({**v, i: 1 - v[i]}) for v in all_vectors(net) for i in net["inputs"]}
    return res == {True, False}


# ----------------------------------------------------------------- layout ----
def spread(i, m, R):
    return round((i + 0.5) * R / m - 0.5)


def layout(net):
    level = {n: 0 for n in net["inputs"]}
    for g in net["gates"]:
        level[g["id"]] = 1 + max(level[s] for s in g["in"])
    cols = {}
    for g in net["gates"]:
        cols.setdefault(level[g["id"]], []).append(g["id"])
    R = max(len(net["inputs"]), max(len(v) for v in cols.values()))
    pos = {n: (0.0, float(spread(i, len(net["inputs"]), R))) for i, n in enumerate(net["inputs"])}
    for lv, ids in cols.items():
        for i, gid in enumerate(ids):
            pos[gid] = (COL_W * lv, float(spread(i, len(ids), R)))
    return pos, R, level


def route(net, pos, R, level):
    """Axis-aligned wires. Long wires travel in free lanes between gate rows."""
    wires, k = [], 0
    for g in net["gates"]:
        gx, gy = pos[g["id"]]
        for j, s in enumerate(g["in"]):
            sx0, sy = pos[s]
            sx = sx0 + (IN_OUT if s in net["inputs"] else GATE_W / 2)
            dx, dy = gx - GATE_W / 2, gy + (-PIN if j == 0 else PIN)
            f1 = 0.1 + 0.07 * (k % 11)
            if level[g["id"]] - level[s] == 1:
                xm = sx + f1 * (dx - sx)
                pts = [(sx, sy), (xm, sy), (xm, dy), (dx, dy)]
            else:
                f2 = 0.1 + 0.07 * ((k + 5) % 11)
                ly = max(-1, min(R - 1, math.floor((sy + dy) / 2))) + 0.5 + 0.035 * ((k % 9) - 4)
                x1, x2 = sx + f1 * 1.1, dx - f2 * 1.1
                pts = [(sx, sy), (x1, sy), (x1, ly), (x2, ly), (x2, dy), (dx, dy)]
            wires.append({"src": s, "dst": g["id"], "pin": j, "pts": pts})
            k += 1
    return wires


def segments(w):
    return [(a, b) for a, b in zip(w["pts"], w["pts"][1:]) if a != b]


def is_h(s):
    return abs(s[0][1] - s[1][1]) < 1e-9


def gate_collision(net, pos, wires):
    """Id of the first gate that any wire passes through, else None."""
    for g in net["gates"]:
        x, y = pos[g["id"]]
        r = (x - GATE_W / 2 + .02, y - GATE_H / 2 + .02, x + GATE_W / 2 - .02, y + GATE_H / 2 - .02)
        for w in wires:
            for a, b in segments(w):
                lx, hx = sorted((a[0], b[0]))
                ly, hy = sorted((a[1], b[1]))
                if lx < r[2] and hx > r[0] and ly < r[3] and hy > r[1]:
                    return g["id"]
    return None


def count_crossings(net, pos, wires):
    """Geometric QA. Returns number of crossovers, or None if the picture is ambiguous
    (wire through a gate, overlapping/touching wires of different signals)."""
    if gate_collision(net, pos, wires) is not None:
        return None
    S = [(w["src"], s) for w in wires for s in segments(w)]
    cross = 0
    for (sa, a), (sb, b) in itertools.combinations(S, 2):
        if sa == sb:
            continue
        ah, bh = is_h(a), is_h(b)
        if ah == bh:  # parallel: must not overlap or nearly coincide
            i = 1 if ah else 0
            if abs(a[0][i] - b[0][i]) < 0.03:
                j = 0 if ah else 1
                lo = max(min(a[0][j], a[1][j]), min(b[0][j], b[1][j]))
                hi = min(max(a[0][j], a[1][j]), max(b[0][j], b[1][j]))
                if hi - lo > 0:
                    return None
            continue
        h, v = (a, b) if ah else (b, a)
        hx0, hx1 = sorted((h[0][0], h[1][0]))
        vy0, vy1 = sorted((v[0][1], v[1][1]))
        vx, hy = v[0][0], h[0][1]
        if hx0 - .03 <= vx <= hx1 + .03 and vy0 - .03 <= hy <= vy1 + .03:
            if hx0 + .03 < vx < hx1 - .03 and vy0 + .03 < hy < vy1 - .03:
                cross += 1
            else:
                return None  # near-touch: could be misread as a junction
    return cross


# ----------------------------------------------------------------- render ----
def render(net, pos, wires, R, cfg, rng, path):
    xmax = max(x for x, _ in pos.values()) + GATE_W / 2 + 1.3
    xmin, ymin, ymax = -0.6, -1.1, R - 0.4
    fig, ax = plt.subplots(figsize=((xmax - xmin) * 0.85, (ymax - ymin) * 0.85), dpi=150)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.set_aspect("equal")
    ax.axis("off")
    if cfg["noise"]:  # blueprint grid + speckle
        for x in [xmin + 0.5 * i for i in range(int((xmax - xmin) / 0.5) + 1)]:
            ax.plot([x, x], [ymin, ymax], color="#c5d0de", lw=0.6, zorder=0)
        for y in [ymin + 0.5 * i for i in range(int((ymax - ymin) / 0.5) + 1)]:
            ax.plot([xmin, xmax], [y, y], color="#c5d0de", lw=0.6, zorder=0)
        ax.scatter([rng.uniform(xmin, xmax) for _ in range(120)], [rng.uniform(ymin, ymax) for _ in range(120)],
                   s=3, color="#8896a8", alpha=0.5, zorder=0)
    fan = {}
    for w in wires:
        fan[w["src"]] = fan.get(w["src"], 0) + 1
    for w in wires:
        ax.plot([p[0] for p in w["pts"]], [p[1] for p in w["pts"]], color="black", lw=2, zorder=2,
                solid_joinstyle="miter")
        if fan[w["src"]] > 1 and w["pts"][1] != w["pts"][2]:  # solid dot = real junction
            ax.plot(*w["pts"][1], "o", ms=6, color="black", zorder=5)
    for n in net["inputs"]:
        x, y = pos[n]
        ax.text(x, y, n, ha="center", va="center", fontsize=16, weight="bold", zorder=4)
        ax.plot([x + 0.18, x + IN_OUT], [y, y], color="black", lw=2, zorder=2)
    for g in net["gates"]:
        x, y = pos[g["id"]]
        ax.add_patch(FancyBboxPatch((x - GATE_W / 2, y - GATE_H / 2), GATE_W, GATE_H,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#eef3fb", ec="black", lw=2, zorder=3))
        ax.text(x, y, g["type"], ha="center", va="center", fontsize=14, weight="bold", zorder=4,
                rotation=rng.uniform(-20, 20) if cfg["rotate"] else 0)
    ox, oy = pos[net["output"]]
    ax.plot([ox + GATE_W / 2, ox + GATE_W / 2 + 0.4], [oy, oy], color="black", lw=2, zorder=2)
    ax.text(ox + GATE_W / 2 + 0.5, oy, "OUT", ha="left", va="center", fontsize=16, weight="bold")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# -------------------------------------------------------------- questions ----
def fmt(v):
    return ", ".join(f"{k}={x}" for k, x in v.items())


CONTEXT = ("The image shows a digital logic circuit. Each box is a logic gate whose type (AND, OR, XOR or NAND) "
           "is written inside it. Signals flow left to right. A solid dot means wires are connected; wires that "
           "cross without a dot are NOT connected.")


def make_questions(net, rng, seed):
    out = lambda v: run(net, v)[net["output"]]
    vecs = all_vectors(net)
    want = seed % 2                      # seed parity -> balanced 0/1 answers
    v = rng.choice([x for x in vecs if out(x) == want])
    fwd = {
        "id": "forward_trace", "kind": "binary", "answer": str(out(v)),
        "prompt": f"{CONTEXT}\n\nGiven inputs {fmt(v)}, what is the binary value at OUT?",
        "inputs": v, "gate_values": {g["id"]: run(net, v)[g["id"]] for g in net["gates"]},
    }
    want_change = (seed // 2) % 2 == 0   # balanced Yes/No answers
    cands = [(x, i) for x in vecs for i in net["inputs"] if (out(x) != out({**x, i: 1 - x[i]})) == want_change]
    v2, i = rng.choice(cands)
    flipped = {**v2, i: 1 - v2[i]}
    cf = {
        "id": "counterfactual_flip", "kind": "yesno", "answer": "Yes" if want_change else "No",
        "prompt": f"{CONTEXT}\n\nInputs are {fmt(v2)}. If input {i} is inverted (0 becomes 1, 1 becomes 0) while all "
                  f"other inputs stay fixed, does the value at OUT change?",
        "inputs": v2, "flipped_input": i,
        "gate_values": {g["id"]: run(net, v2)[g["id"]] for g in net["gates"]},
        "gate_values_after_flip": {g["id"]: run(net, flipped)[g["id"]] for g in net["gates"]},
    }
    return [fwd, cf]


def validate(net, questions, img_path):
    """Verification evidence stored with every task."""
    both_agree = all(run(net, v)[net["output"]] == run_rec(net, v) for v in all_vectors(net))
    fwd, cf = questions
    fwd_ok = str(run_rec(net, fwd["inputs"])) == fwd["answer"]
    i = cf["flipped_input"]
    changed = run_rec(net, cf["inputs"]) != run_rec(net, {**cf["inputs"], i: 1 - cf["inputs"][i]})
    cf_ok = ("Yes" if changed else "No") == cf["answer"]
    im = Image.open(img_path).convert("L")
    lo, hi = im.getextrema()
    return {"evaluators_agree_on_all_vectors": both_agree, "forward_recheck": fwd_ok,
            "counterfactual_recheck": cf_ok, "image_size": list(im.size), "image_not_blank": hi - lo > 100,
            "passed": bool(both_agree and fwd_ok and cf_ok and hi - lo > 100)}


def make_task(seed, tier, outdir):
    cfg = TIERS[tier]
    for attempt in range(5000):
        rng = random.Random(f"circuittrace:{tier}:{seed}:{attempt}")
        net = build_netlist(rng, cfg["gates"], cfg["inputs"])
        if not net or not all_inputs_matter(net) or not has_both_flip_outcomes(net):
            continue
        pos, R, level = layout(net)
        wires = route(net, pos, R, level)
        n = count_crossings(net, pos, wires)
        if n is not None and cfg["cross"][0] <= n <= cfg["cross"][1]:
            break
    else:
        raise RuntimeError(f"no valid {tier} circuit for seed {seed}")
    task_id = f"{tier}_{seed:04d}"
    img = Path(outdir) / f"{task_id}.png"
    render(net, pos, wires, R, cfg, rng, img)
    qs = make_questions(net, rng, seed)
    return {"task_id": task_id, "seed": seed, "tier": tier, "image": img.name, "netlist": net,
            "crossings": n, "generation_attempts": attempt + 1, "questions": qs,
            "validation": validate(net, qs, img)}


def main():
    ap = argparse.ArgumentParser(description="CircuitTrace-Eval task generator")
    ap.add_argument("--seed", type=int, default=42, help="base seed; task i uses seed+i")
    ap.add_argument("--count", type=int, default=5, help="tasks per tier")
    ap.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    ap.add_argument("--out", default="outputs/dataset")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tasks = [make_task(a.seed + i, t, a.out) for t in a.tiers for i in range(a.count)]
    (Path(a.out) / "tasks.json").write_text(json.dumps(tasks, indent=2))
    print(f"{'task':<14}{'gates':>6}{'cross':>7}{'tries':>7}  verified")
    for t in tasks:
        print(f"{t['task_id']:<14}{len(t['netlist']['gates']):>6}{t['crossings']:>7}"
              f"{t['generation_attempts']:>7}  {t['validation']['passed']}")
    print(f"\n{len(tasks)} tasks -> {a.out}/tasks.json  (all verified: {all(t['validation']['passed'] for t in tasks)})")


if __name__ == "__main__":
    main()
