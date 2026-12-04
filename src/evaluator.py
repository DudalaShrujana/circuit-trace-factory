#!/usr/bin/env python3
"""Evaluate vision models on CircuitTrace-Eval tasks.

    python src/evaluator.py --models random                                   # free chance baseline
    python src/evaluator.py --models gemini-3.5-flash-lite gemini-3.1-flash-lite   # needs GEMINI_API_KEY in .env
    python src/evaluator.py --models gemini-3.1-flash-lite --resume           # continue an interrupted run

Every answer is written to outputs/benchmark_<model>.csv the moment it arrives, so a crash, a lost connection or a
closed laptop never loses a run. An existing results file is never overwritten unless you pass --overwrite.
"""
import argparse
import csv
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

FIELDS = ["model", "task_id", "tier", "qtype", "truth", "pred", "correct", "raw"]
SUFFIX = {
    "binary": "\n\nRead each gate's type and wiring carefully, compute step by step, then end with one final line "
              "in exactly this format:\nANSWER: 0   (or ANSWER: 1)",
    "yesno": "\n\nRead each gate's type and wiring carefully, compute step by step, then end with one final line "
             "in exactly this format:\nANSWER: Yes   (or ANSWER: No)",
}


def load_env(path=".env"):
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def parse(text, kind):
    m = re.findall(r"ANSWER\s*[:=]\s*\**\s*(\w+)", text or "", re.I)
    if not m:
        return None
    a = m[-1].lower()
    if kind == "binary":
        return a if a in ("0", "1") else None
    return {"yes": "Yes", "no": "No"}.get(a)


def make_caller(model):
    if model == "random":  # chance baseline, no API needed
        rng = random.Random(0)
        return lambda img, prompt, kind: "ANSWER: " + rng.choice(["0", "1"] if kind == "binary" else ["Yes", "No"])
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def call(img, prompt, kind):
        for attempt in range(4):
            try:
                r = client.models.generate_content(
                    model=model,
                    contents=[types.Part.from_bytes(data=img, mime_type="image/png"), prompt])
                return r.text
            except Exception as e:  # rate limits, 503s, network drops
                print(f"  retry {attempt + 1}: {str(e)[:80]}")
                time.sleep(3 * 2 ** attempt)
        return ""

    return call


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/dataset")
    ap.add_argument("--models", nargs="+", default=["random"])
    ap.add_argument("--limit", type=int, default=0, help="only first N tasks (saves API quota)")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between API calls")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run (re-asks failed answers)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    a = ap.parse_args()
    load_env()
    tasks = json.loads((Path(a.data) / "tasks.json").read_text(encoding="utf-8"))
    if a.limit:
        tasks = tasks[:a.limit]
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    # refuse to clobber existing results before spending any API quota
    paths = {m: out / f"benchmark_{m.replace('/', '_')}.csv" for m in a.models}
    for m, p in paths.items():
        if p.exists() and not (a.resume or a.overwrite):
            raise SystemExit(f"{p} already exists. Use --resume to continue it or --overwrite to replace it.")

    rows = []
    for model in a.models:
        path, done = paths[model], {}
        if a.resume and path.exists():  # keep answers that were parsed; re-ask the ones that failed
            done = {(r["task_id"], r["qtype"]): r for r in read_rows(path) if r["pred"] not in ("", "None")}
            print(f"{model}: resuming, {len(done)} good answers already saved")
        call = make_caller(model)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in done.values():
                w.writerow(r)
            f.flush()
            for t in tasks:
                img = (Path(a.data) / t["image"]).read_bytes()
                asked = False
                for q in t["questions"]:
                    key = (t["task_id"], q["id"])
                    if key in done:
                        rows.append(done[key])
                        continue
                    raw = call(img, q["prompt"] + SUFFIX[q["kind"]], q["kind"])
                    pred = parse(raw, q["kind"])
                    r = {"model": model, "task_id": t["task_id"], "tier": t["tier"], "qtype": q["id"],
                         "truth": q["answer"], "pred": pred, "correct": int(pred == q["answer"]),
                         "raw": (raw or "").replace("\n", " ")[-300:]}
                    w.writerow(r)
                    f.flush()  # saved immediately
                    rows.append(r)
                    asked = True
                    if model != "random":
                        time.sleep(a.delay)
                print(f"{model}: {t['task_id']} {'done' if asked else 'already saved'}")

    agg = defaultdict(lambda: [0, 0, 0])  # correct, total, unparsed
    for r in rows:
        c = int(r["correct"])
        unparsed = r["pred"] in (None, "", "None")
        for key in [(r["model"], r["tier"], r["qtype"]), (r["model"], "ALL", r["qtype"]), (r["model"], r["tier"], "ALL")]:
            agg[key][0] += c
            agg[key][1] += 1
            agg[key][2] += unparsed
    mw = max(len(m) for m in a.models) + 2
    print(f"\n{'model':<{mw}}{'tier':<8}{'question':<22}{'acc':>6}{'n':>5}{'unparsed':>10}")
    for (m, tier, qt), (c, n, u) in sorted(agg.items()):
        print(f"{m:<{mw}}{tier:<8}{qt:<22}{c / n:>6.0%}{n:>5}{u:>10}")
    print("\nSaved per-model files outputs/benchmark_<model>.csv  (chance level is ~50%)")
    print("Next: python src/report.py --update-readme README.md")


if __name__ == "__main__":
    main()
