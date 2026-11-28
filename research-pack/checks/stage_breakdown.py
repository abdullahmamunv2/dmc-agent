"""Pooled vs within-stage error for a set of predictions, against the stage-mean oracle.

Usage: python stage_breakdown.py preds.csv [--data SpectroFood_dataset.csv] [--split plsr_split_ks70_15_15.csv]
preds.csv: columns `Mush No` (M12 or 12) and `y_pred`. The true values come
from the dataset, never from the predictions file.

The oracle predicts each sample as its stage's mean over the `cal` samples.
Exit 1 if a prediction ID is unknown or duplicated. Prints the table either
way: within-stage RMSE above the oracle's means the model does not resolve
dry matter inside a stage.
"""
import csv
import math
import sys
from collections import defaultdict


def num(s):
    return int(str(s).strip().lstrip("M"))


def arg(flag, default):
    a = sys.argv
    return a[a.index(flag) + 1] if flag in a else default


def rmse(pairs):
    return math.sqrt(sum((t - p) ** 2 for t, p in pairs) / len(pairs))


def r2(pairs):
    m = sum(t for t, _ in pairs) / len(pairs)
    ss = sum((t - m) ** 2 for t, _ in pairs)
    return 1 - sum((t - p) ** 2 for t, p in pairs) / ss if ss else float("nan")


def main():
    data = arg("--data", "SpectroFood_dataset.csv")
    split = arg("--split", "plsr_split_ks70_15_15.csv")
    y = {num(r["Mush No"]): float(r["Dry matter"]) for r in csv.DictReader(open(data, encoding="utf-8-sig"))}
    part = {num(r["Mush No"]): r["split"] for r in csv.DictReader(open(split, encoding="utf-8-sig"))}
    stage = {i: (i - 1) // 50 for i in y}
    cal = defaultdict(list)
    for i, v in y.items():
        if part.get(i) == "cal":
            cal[stage[i]].append(v)
    oracle = {s: sum(v) / len(v) for s, v in cal.items()}

    preds, errors = {}, []
    for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
        i = num(r["Mush No"])
        if i not in y:
            errors.append(f"unknown ID {r['Mush No']}")
        elif i in preds:
            errors.append(f"duplicate ID {r['Mush No']}")
        else:
            preds[i] = float(r["y_pred"])

    def row(label, ids):
        m = [(y[i], preds[i]) for i in ids]
        o = [(y[i], oracle[stage[i]]) for i in ids]
        print(f"{label:10s} n={len(ids):<4} model RMSE {rmse(m):.4f} R2 {r2(m):7.2f} | "
              f"oracle RMSE {rmse(o):.4f}")

    ids = sorted(preds)
    print(f"sets: {sorted(set(part.get(i, '?') for i in ids))}")
    row("pooled", ids)
    for s in range(5):
        k = [i for i in ids if stage[i] == s]
        if len(k) >= 2:
            row(f"stage {s}", k)
    for e in errors:
        print("FAIL", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
