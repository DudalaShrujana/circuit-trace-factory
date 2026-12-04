#!/usr/bin/env python3
"""QA gatekeeper for CircuitTrace-Eval.

1. Re-checks every generated task from scratch (schema, netlist, image, answers, geometry, label overlap).
2. Runs NEGATIVE MUTATION TESTS: deliberately corrupts good tasks and proves the validator rejects each one.
Writes outputs/qa_audit.json. Exit code 1 if a real task fails or a mutation slips through.

    python src/validator.py
"""
import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

import generator as G

REQ_TASK = {"task_id", "seed", "tier", "image", "netlist", "crossings", "questions"}
REQ_Q = {"id", "kind", "answer", "prompt", "inputs", "gate_values"}
MIN_W, MIN_H = 600, 250


def boxes_overlap(a, b, margin=0.1):
    return a[0] < b[2] + margin and a[2] > b[0] - margin and a[1] < b[3] + margin and a[3] > b[1] - margin


def dead_inputs(net):
    """Inputs that never change OUT, whatever the other inputs are."""
    out = lambda v: G.run(net, v)[net["output"]]
    vecs = G.all_vectors(net)
    return [i for i in net["inputs"] if not any(out(v) != out({**v, i: 1 - v[i]}) for v in vecs)]


def check_task(task, data_dir, wires=None):
    """Return a list of error strings (empty list = task is valid)."""
    miss = REQ_TASK - set(task)
    if miss:
        return [f"schema: missing keys {sorted(miss)}"]
    if task["tier"] not in G.TIERS:
        return [f"schema: unknown tier {task['tier']!r}"]
    cfg, net, errs = G.TIERS[task["tier"]], task["netlist"], []

    # --- netlist structure (must be a valid DAG that matches the tier) ---
    try:
        seen = set(net["inputs"])
        if len(seen) != cfg["inputs"] or len(net["gates"]) != cfg["gates"]:
            errs.append("netlist: input/gate count does not match tier")
        for g in net["gates"]:
            if g["type"] not in G.GATES:
                errs.append(f"netlist: bad gate type {g['type']!r}")
            if len(g["in"]) != 2 or g["in"][0] == g["in"][1]:
                errs.append(f"netlist: {g['id']} must have two different inputs")
            for s in g["in"]:
                if s not in seen:
                    errs.append(f"netlist: {g['id']} reads undefined/forward signal {s!r}")
            if g["id"] in seen:
                errs.append(f"netlist: duplicate id {g['id']}")
            seen.add(g["id"])
        if net["output"] != net["gates"][-1]["id"]:
            errs.append("netlist: output is not the last gate")
    except (KeyError, TypeError, IndexError) as e:
        return errs + [f"schema: netlist malformed ({e!r})"]
    if errs:
        return errs  # cannot evaluate a broken netlist
    used = {s for g in net["gates"] for s in g["in"]}
    for s in net["inputs"] + [g["id"] for g in net["gates"][:-1]]:
        if s not in used:
            errs.append(f"netlist: signal {s} is never used")
    for i in dead_inputs(net):
        errs.append(f"netlist: dead input {i}: OUT never depends on it")

    # --- image ---
    img_path = Path(data_dir) / task["image"]
    if not img_path.exists():
        errs.append("image: file missing")
    else:
        try:
            im = Image.open(img_path).convert("L")
            lo, hi = im.getextrema()
            if im.size[0] < MIN_W or im.size[1] < MIN_H:
                errs.append(f"image: too small {im.size}")
            if hi - lo < 100:
                errs.append("image: blank / no contrast")
        except Exception as e:
            errs.append(f"image: unreadable ({e!r})")

    # --- questions: answers recomputed with the independent recursive evaluator ---
    qs = {q.get("id"): q for q in task["questions"]}
    if set(qs) != {"forward_trace", "counterfactual_flip"}:
        return errs + ["questions: need exactly forward_trace and counterfactual_flip"]
    for q in qs.values():
        if REQ_Q - set(q):
            return errs + [f"schema: question missing {sorted(REQ_Q - set(q))}"]
        if set(q["inputs"]) != set(net["inputs"]) or any(v not in (0, 1) for v in q["inputs"].values()):
            errs.append(f"{q['id']}: input assignment invalid")
            return errs
        if G.fmt(q["inputs"]) not in q["prompt"]:
            errs.append(f"{q['id']}: prompt does not state the input values")
        if q["gate_values"] != {g["id"]: G.run(net, q["inputs"])[g["id"]] for g in net["gates"]}:
            errs.append(f"{q['id']}: stored gate_values disagree with recomputation")
    f, c = qs["forward_trace"], qs["counterfactual_flip"]
    if str(G.run_rec(net, f["inputs"])) != f["answer"]:
        errs.append("forward_trace: wrong answer")
    i = c.get("flipped_input")
    if i not in net["inputs"]:
        errs.append("counterfactual_flip: flipped_input is not an input")
    else:
        changed = G.run_rec(net, c["inputs"]) != G.run_rec(net, {**c["inputs"], i: 1 - c["inputs"][i]})
        if ("Yes" if changed else "No") != c["answer"]:
            errs.append("counterfactual_flip: wrong answer")
        if f"input {i} " not in c["prompt"]:
            errs.append("counterfactual_flip: prompt names a different input")

    # --- geometry: rebuild the drawing and re-count crossovers; check label/gate overlap ---
    pos, R, level = G.layout(net)
    wires = wires if wires is not None else G.route(net, pos, R, level)
    hit = G.gate_collision(net, pos, wires)
    n = None if hit else G.count_crossings(net, pos, wires)
    if hit:
        errs.append(f"geometry: wire passes through gate {hit}")
    elif n is None:
        errs.append("geometry: ambiguous layout (touching or overlapping wires)")
    elif n != task["crossings"]:
        errs.append(f"geometry: stored crossings {task['crossings']} != recomputed {n}")
    elif not cfg["cross"][0] <= n <= cfg["cross"][1]:
        errs.append(f"geometry: {n} crossings outside tier range {cfg['cross']}")
    items = [(k, (pos[k][0] - .2, pos[k][1] - .25, pos[k][0] + .2, pos[k][1] + .25)) for k in net["inputs"]]
    items += [(g["id"], (pos[g["id"]][0] - G.GATE_W / 2, pos[g["id"]][1] - G.GATE_H / 2,
                         pos[g["id"]][0] + G.GATE_W / 2, pos[g["id"]][1] + G.GATE_H / 2)) for g in net["gates"]]
    ox, oy = pos[net["output"]]
    items.append(("OUT", (ox + G.GATE_W / 2 + .5, oy - .25, ox + G.GATE_W / 2 + 1.2, oy + .25)))
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            if boxes_overlap(items[a][1], items[b][1]):
                errs.append(f"layout: labels/gates {items[a][0]} and {items[b][0]} overlap")
    return errs


# ------------------------------------------------------------ mutations ----
def m_flip_forward(t, d):
    t["questions"][0]["answer"] = "1" if t["questions"][0]["answer"] == "0" else "0"
    return t, d


def m_flip_counterfactual(t, d):
    t["questions"][1]["answer"] = "No" if t["questions"][1]["answer"] == "Yes" else "Yes"
    return t, d


def m_missing_image(t, d):
    t["image"] = "does_not_exist.png"
    return t, d


def m_blank_image(t, d):
    tmp = Path(tempfile.mkdtemp())
    Image.new("RGB", (1200, 500), "white").save(tmp / t["image"])
    return t, tmp


def m_tiny_image(t, d):
    tmp = Path(tempfile.mkdtemp())
    im = Image.open(Path(d) / t["image"]).resize((100, 50))
    im.save(tmp / t["image"])
    return t, tmp


def m_undefined_signal(t, d):
    t["netlist"]["gates"][-1]["in"][0] = "Z"
    return t, d


def m_same_input_twice(t, d):
    g = t["netlist"]["gates"][0]
    g["in"][1] = g["in"][0]
    return t, d


def m_gate_type_change(t, d):
    """Change one gate type so the stored gate_values become inconsistent."""
    net = t["netlist"]
    for g in net["gates"]:
        for new in G.GATES:
            if new == g["type"]:
                continue
            old, g["type"] = g["type"], new
            if any(G.run(net, q["inputs"])[x["id"]] != q["gate_values"][x["id"]]
                   for q in t["questions"] for x in net["gates"]):
                return t, d
            g["type"] = old
    return t, d


def m_wrong_crossings(t, d):
    t["crossings"] += 3
    return t, d


def m_prompt_missing_inputs(t, d):
    t["questions"][0]["prompt"] = "What is the value at OUT?"
    return t, d


def m_drop_question(t, d):
    t["questions"] = t["questions"][:1]
    return t, d


def m_bad_tier_value(t, d):
    t["questions"][0]["inputs"]["A"] = 7
    return t, d


MUTATIONS = [m_flip_forward, m_flip_counterfactual, m_missing_image, m_blank_image, m_tiny_image,
             m_undefined_signal, m_same_input_twice, m_gate_type_change, m_wrong_crossings,
             m_prompt_missing_inputs, m_drop_question, m_bad_tier_value]


def inject_dead_input(task):
    """Rewire one gate pin so that some input no longer affects OUT (found by brute force)."""
    net = task["netlist"]
    for gi, g in enumerate(net["gates"]):
        earlier = net["inputs"] + [x["id"] for x in net["gates"][:gi]]
        for pin in (0, 1):
            for new in earlier:
                if new in g["in"]:
                    continue
                t2 = copy.deepcopy(task)
                t2["netlist"]["gates"][gi]["in"][pin] = new
                if dead_inputs(t2["netlist"]):
                    return t2, f"rewired {g['id']} pin {pin}: {g['in'][pin]} -> {new}"
    return None, "no single rewire produced a dead input"


def verify_guardrails(tasks, data_dir, out_path):
    """Inject 3 known defects into good tasks and prove the validator catches each one."""
    control = all(not check_task(t, data_dir) for t in tasks)  # no false alarms on clean data
    defects = []

    # 1) dead input
    caught, how, msg = False, "no task could be mutated", None
    for t in tasks:
        t2, how = inject_dead_input(t)
        if t2:
            errs = check_task(t2, data_dir)
            msg = next((e for e in errs if "dead input" in e), errs[0] if errs else None)
            caught = any("dead input" in e for e in errs)
            break
    defects.append({"defect": "dead input", "injected": how, "caught": caught, "validator_message": msg})

    # 2) wire-through-gate collision
    base = next(t for t in tasks if t["tier"] == "hard")
    net = base["netlist"]
    pos, R, level = G.layout(net)
    wires = G.route(net, pos, R, level)
    gate = net["gates"][len(net["gates"]) // 2]["id"]
    gx, gy = pos[gate]
    wires[0] = dict(wires[0], pts=[(gx - 1.4, gy), (gx + 1.4, gy)])
    errs = check_task(base, data_dir, wires=wires)
    msg = next((e for e in errs if "passes through gate" in e), errs[0] if errs else None)
    defects.append({"defect": "wire-through-gate collision", "injected": f"wire 0 re-routed straight through {gate}",
                    "caught": any("passes through gate" in e for e in errs), "validator_message": msg})

    # 3) corrupted ground-truth answer
    t3, _ = m_flip_forward(copy.deepcopy(base), data_dir)
    errs = check_task(t3, data_dir)
    msg = next((e for e in errs if "wrong answer" in e), errs[0] if errs else None)
    defects.append({"defect": "corrupted ground-truth answer", "injected": "forward_trace answer inverted",
                    "caught": any("wrong answer" in e for e in errs), "validator_message": msg})

    k = sum(d["caught"] for d in defects)
    ok = k == len(defects) and control
    result = f"{'PASS' if ok else 'FAIL'}: Validator caught {k}/{len(defects)} injected defects"
    report = {"result": result, "clean_tasks_checked": len(tasks), "clean_tasks_all_pass": control, "defects": defects}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2))
    print(result)
    for d in defects:
        print(f"  {'caught' if d['caught'] else 'MISSED'}  {d['defect']:<30} {d['validator_message']}")
    print(f"  control: {len(tasks)} clean tasks, no false alarms = {control}\nReport saved to {out_path}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/dataset")
    ap.add_argument("--out", default="outputs/qa_audit.json")
    ap.add_argument("--verify-guardrails", action="store_true",
                    help="inject 3 known defects and prove the validator catches them")
    ap.add_argument("--report", default="outputs/validation_report.json")
    a = ap.parse_args()
    tasks = json.loads((Path(a.data) / "tasks.json").read_text())
    if a.verify_guardrails:
        sys.exit(verify_guardrails(tasks, a.data, a.report))

    real = {t["task_id"]: check_task(t, a.data) for t in tasks}
    failed = {k: v for k, v in real.items() if v}

    # balance report: guessing should not be a winning strategy
    fwd = [t["questions"][0]["answer"] for t in tasks]
    cf = [t["questions"][1]["answer"] for t in tasks]
    balance = {"forward_ones": f"{fwd.count('1')}/{len(fwd)}", "counterfactual_yes": f"{cf.count('Yes')}/{len(cf)}"}

    results = []
    for tier in G.TIERS:  # mutate one good task per tier, with every mutation
        base = next((t for t in tasks if t["tier"] == tier), None)
        if base is None:
            continue
        for mut in MUTATIONS:
            t2, d2 = mut(copy.deepcopy(base), a.data)
            errs = check_task(t2, d2)
            results.append({"tier": tier, "mutation": mut.__name__, "caught": bool(errs),
                            "first_error": errs[0] if errs else None})
    missed = [r for r in results if not r["caught"]]

    audit = {"tasks_checked": len(tasks), "tasks_passed": len(tasks) - len(failed), "task_failures": failed,
             "answer_balance": balance,
             "mutation_tests": {"total": len(results), "caught": len(results) - len(missed),
                                "missed": missed, "details": results}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(audit, indent=2))

    print(f"Real tasks:     {audit['tasks_passed']}/{len(tasks)} pass")
    print(f"Answer balance: {balance}")
    print(f"Mutation tests: {audit['mutation_tests']['caught']}/{len(results)} corrupted samples rejected")
    for r in results[:len(MUTATIONS)]:
        print(f"  {'REJECTED' if r['caught'] else 'MISSED  '}  {r['mutation']:<24} -> {r['first_error']}")
    print(f"Audit saved to {a.out}")
    sys.exit(1 if failed or missed else 0)


if __name__ == "__main__":
    main()
