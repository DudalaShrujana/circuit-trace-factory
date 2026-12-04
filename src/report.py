import argparse
import csv
import glob
import io
import math
import os
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def wilson_err_bars(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p_pct = (k / n) * 100.0
    lo, hi = wilson_ci(k, n, z)
    return max(0.0, p_pct - lo), max(0.0, hi - p_pct)


def read_csv_text(path):
    """Decode without modifying the file: UTF-8 first, then Windows cp1252 (older evaluator runs)."""
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_rows():
    """One model -> one run: if several CSVs hold the same model, use the most complete file and say so."""
    runs = defaultdict(list)  # model -> [(rows, path)]
    for path in sorted(glob.glob("outputs/benchmark_*.csv")):
        reader = csv.DictReader(io.StringIO(read_csv_text(path), newline=""))
        if not reader.fieldnames or "correct" not in reader.fieldnames:
            continue
        by_model = defaultdict(list)
        for r in reader:
            by_model[r["model"]].append(r)
        for m, rs in by_model.items():
            runs[m].append((rs, path))
    rows = []
    for m, cands in runs.items():
        rs, path = max(cands, key=lambda c: (len(c[0]), os.path.getmtime(c[1])))
        rows.extend(rs)
        ignored = [os.path.basename(p) for r, p in cands if p != path]
        print(f"[data] {m}: using {os.path.basename(path)} ({len(rs)} answers)"
              + (f"; ignoring {', '.join(ignored)}" if ignored else ""))
    return rows


def compute_majority_baseline(ref_rows):
    by_cell = defaultdict(list)
    for r in ref_rows:
        by_cell[(r["tier"], r["qtype"])].append(r["truth"].strip())

    maj_counts = {}
    for (t, q), truths in by_cell.items():
        top_count = Counter(truths).most_common(1)[0][1]
        maj_counts[(t, q)] = (top_count, len(truths))

    res = {}
    for t in ["easy", "medium", "hard"]:
        for q in ["forward_trace", "counterfactual_flip"]:
            res[(t, q)] = maj_counts.get((t, q), (0, 0))
        k_t = sum(res[(t, q)][0] for q in ["forward_trace", "counterfactual_flip"])
        n_t = sum(res[(t, q)][1] for q in ["forward_trace", "counterfactual_flip"])
        res[(t, "ALL")] = (k_t, n_t)

    k_all = sum(res[(t, "ALL")][0] for t in ["easy", "medium", "hard"])
    n_all = sum(res[(t, "ALL")][1] for t in ["easy", "medium", "hard"])
    res[("ALL", "ALL")] = (k_all, n_all)
    return res


def make_charts(stats, models):
    real_models = [m for m in models if m != "random"]
    if not real_models:
        return

    palette = ["#257de0", "#f47230", "#00b894", "#7c3aed"]

    tiers = ["easy", "medium", "hard"]
    tier_labels = [
        "Easy\n(2 gates, 0 cross)",
        "Medium\n(4 gates, 1-2 cross)",
        "Hard\n(6 gates, 2-4 cross + noise)",
    ]
    x = np.arange(len(tiers))
    width = 0.68 / max(1, len(real_models))

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    for idx, m in enumerate(real_models):
        accs, errs = [], []
        for t in tiers:
            k, n, _ = stats[(m, t, "ALL")]
            accs.append((k / n * 100.0) if n else 0.0)
            errs.append(wilson_err_bars(k, n))
        errs_arr = np.array(errs).T
        offset = (idx - (len(real_models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            accs,
            width * 0.92,
            yerr=errs_arr,
            capsize=4,
            label=f"{m} (n=60/tier)",
            color=palette[idx % len(palette)],
            error_kw=dict(ecolor="#1e293b", lw=1),
        )
        for xi, a, e in zip(x + offset, accs, errs):
            ax.text(xi, min(a + e[1], 100.0) + 2, f"{a:.0f}%", ha="center", fontsize=9)

    ax.axhline(50, color="#666666", linestyle="--", linewidth=1.1, label="Random chance (50%)")
    ax.set_ylabel("Accuracy (%) with 95% Wilson CI")
    ax.set_title("CircuitTrace-Eval (90 Tasks): Accuracy by Wiring & Noise Tier")
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8.5)
    plt.tight_layout()
    plt.savefig("outputs/chart_tier_accuracy.png", bbox_inches="tight")
    plt.close()

    qtypes = ["forward_trace", "counterfactual_flip"]
    q_labels = [
        "Forward trace\n(Single-pass propagation)",
        "Counterfactual flip\n(Causal sensitivity)",
    ]
    x2 = np.arange(len(qtypes))
    width2 = 0.64 / max(1, len(real_models))

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
    for idx, m in enumerate(real_models):
        accs, errs = [], []
        for q in qtypes:
            k, n, _ = stats[(m, "hard", q)]
            accs.append((k / n * 100.0) if n else 0.0)
            errs.append(wilson_err_bars(k, n))
        errs_arr = np.array(errs).T
        offset = (idx - (len(real_models) - 1) / 2.0) * width2
        bars = ax.bar(
            x2 + offset,
            accs,
            width2 * 0.92,
            yerr=errs_arr,
            capsize=4,
            label=f"{m} (n=30/cell)",
            color=palette[idx % len(palette)],
            error_kw=dict(ecolor="#1e293b", lw=1),
        )
        for xi, a, e in zip(x2 + offset, accs, errs):
            ax.text(xi, min(a + e[1], 100.0) + 2, f"{a:.0f}%", ha="center", fontsize=9)

    ax.axhline(50, color="#666666", linestyle="--", linewidth=1.1, label="Random chance (50%)")
    ax.set_ylabel("Hard-tier accuracy (%) with 95% Wilson CI")
    ax.set_title("Hard Tier (6 Gates + Crossings): Forward vs. Counterfactual")
    ax.set_xticks(x2)
    ax.set_xticklabels(q_labels)
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8.5)
    plt.tight_layout()
    plt.savefig("outputs/chart_hard_bottleneck.png", bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-readme", default=None)
    args = parser.parse_args()

    rows = load_rows()
    if not rows:
        raise FileNotFoundError("No outputs/benchmark_*.csv files found.")

    stats = defaultdict(lambda: [0, 0, 0])
    models = sorted({r["model"] for r in rows})

    for r in rows:
        m = r["model"]
        t = r["tier"]
        q = r["qtype"]
        ok = int(str(r["correct"]).strip() == "1")
        unp = int(str(r["pred"]).strip() in ("", "UNPARSED", "None", "null"))

        for key in [(m, "ALL", "ALL"), (m, "ALL", q), (m, t, "ALL"), (m, t, q)]:
            stats[key][0] += ok
            stats[key][1] += 1
            stats[key][2] += unp

    os.makedirs("outputs", exist_ok=True)

    with open("outputs/all_models_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "tier", "qtype", "correct", "n", "accuracy", "ci95_low", "ci95_high", "unparsed"])
        for (m, t, q) in sorted(stats.keys()):
            k, n, unp = stats[(m, t, q)]
            acc = round(k / n, 4) if n else 0.0
            lo, hi = wilson_ci(k, n)
            w.writerow([m, t, q, k, n, acc, round(lo, 1), round(hi, 1), unp])

    ref_model = [m for m in models if m != "random"][0] if any(m != "random" for m in models) else models[0]
    ref_rows = [r for r in rows if r["model"] == ref_model]
    maj = compute_majority_baseline(ref_rows)

    def pct(k, n):
        return f"{round(k / n * 100)}%" if n else "-"

    def ci_str(k, n):
        lo, hi = wilson_ci(k, n)
        return f"{round(k / n * 100)}% ({round(lo)}-{round(hi)}%)" if n else "-"

    table_lines = [
        "90 tasks, 180 questions per model. Chance level is 50%. Auto-generated by `python src/report.py --update-readme README.md`.",
        "",
        "| Model | Easy | Medium | Hard | Overall (95% CI) | Hard: forward trace | Hard: counterfactual flip | n |",
        "|---|---|---|---|---|---|---|---|",
    ]

    if "random" in models:
        k_e, n_e, _ = stats[("random", "easy", "ALL")]
        k_m, n_m, _ = stats[("random", "medium", "ALL")]
        k_h, n_h, _ = stats[("random", "hard", "ALL")]
        k_a, n_a, _ = stats[("random", "ALL", "ALL")]
        k_hf, n_hf, _ = stats[("random", "hard", "forward_trace")]
        k_hc, n_hc, _ = stats[("random", "hard", "counterfactual_flip")]
        table_lines.append(
            f"| random | {pct(k_e,n_e)} | {pct(k_m,n_m)} | {pct(k_h,n_h)} | {ci_str(k_a,n_a)} | {pct(k_hf,n_hf)} | {pct(k_hc,n_hc)} | {n_a} |"
        )

    table_lines.append(
        f"| always-majority guess | {pct(*maj[('easy','ALL')])} | {pct(*maj[('medium','ALL')])} | {pct(*maj[('hard','ALL')])} | {ci_str(*maj[('ALL','ALL')])} | {pct(*maj[('hard','forward_trace')])} | {pct(*maj[('hard','counterfactual_flip')])} | {maj[('ALL','ALL')][1]} |"
    )

    real_models = sorted(
        [m for m in models if m != "random"],
        key=lambda m: stats[(m, "ALL", "ALL")][0],
    )
    for m in real_models:
        k_e, n_e, _ = stats[(m, "easy", "ALL")]
        k_m, n_m, _ = stats[(m, "medium", "ALL")]
        k_h, n_h, _ = stats[(m, "hard", "ALL")]
        k_a, n_a, _ = stats[(m, "ALL", "ALL")]
        k_hf, n_hf, _ = stats[(m, "hard", "forward_trace")]
        k_hc, n_hc, _ = stats[(m, "hard", "counterfactual_flip")]
        table_lines.append(
            f"| {m} | {pct(k_e,n_e)} | {pct(k_m,n_m)} | {pct(k_h,n_h)} | {ci_str(k_a,n_a)} | {pct(k_hf,n_hf)} | {pct(k_hc,n_hc)} | {n_a} |"
        )

    results_block = "\n".join(table_lines)

    with open("outputs/leaderboard.md", "w", encoding="utf-8") as f:
        f.write("## Leaderboard\n\n" + results_block + "\n")

    failures = [r for r in rows if r["model"] != "random" and str(r["correct"]).strip() != "1"]
    fail_lines = [f"# Failure Analysis ({len(failures)} total errors across evaluated models)", ""]
    for r in failures:
        excerpt = " ".join(r.get("raw", "").splitlines())[:180]
        fail_lines.append(
            f"- **{r['model']}** | `{r['task_id']}` ({r['tier']}, `{r['qtype']}`): truth=`{r['truth']}`, pred=`{r['pred']}` - {excerpt}..."
        )
    with open("outputs/failures.md", "w", encoding="utf-8") as f:
        f.write("\n".join(fail_lines) + "\n")

    make_charts(stats, models)

    if args.update_readme and os.path.exists(args.update_readme):
        with open(args.update_readme, encoding="utf-8") as f:
            readme = f.read()
        pattern = r"(<!-- RESULTS:START -->).*?(<!-- RESULTS:END -->)"
        replacement = f"\\1\n{results_block}\n\\2"
        new_readme, count = re.subn(pattern, replacement, readme, flags=re.DOTALL)
        if count:
            with open(args.update_readme, "w", encoding="utf-8") as f:
                f.write(new_readme)
            print(f"Updated {args.update_readme}")

    print("\n" + results_block + "\n")
    print("Saved outputs/leaderboard.md, outputs/failures.md, outputs/all_models_summary.csv, and charts.")


if __name__ == "__main__":
    main()