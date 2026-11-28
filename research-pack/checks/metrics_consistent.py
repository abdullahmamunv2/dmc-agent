"""Fail if reported R2 / RMSE / RPD triples cannot all be true.

RPD = SD(y, ddof=1) / RMSE and R2 = 1 - RMSE^2 / var(y, ddof=0), so on N
samples RPD = sqrt(N / (N - 1)) / sqrt(1 - R2). Rows that break this were
typed, not computed.

Usage: python metrics_consistent.py results.json [--tol 0.03]
results.json: a list of {"name", "N", "R2", "RPD"} (extra keys are ignored).
Exit 1 if any row is inconsistent.
"""
import json
import math
import sys


def implied_rpd(n, r2):
    return math.sqrt(n / (n - 1)) / math.sqrt(1 - r2)


def main():
    args = sys.argv[1:]
    tol = 0.03
    if "--tol" in args:
        i = args.index("--tol")
        tol = float(args[i + 1])
        del args[i:i + 2]
    rows = json.load(open(args[0]))
    bad = 0
    for r in rows:
        want = implied_rpd(r["N"], r["R2"])
        ok = abs(want - r["RPD"]) <= tol
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {r.get('name', '?'):32s} "
              f"N={r['N']:<4} R2={r['R2']:.4f} RPD reported {r['RPD']:.3f}, implied {want:.3f}")
    print(f"{bad} inconsistent of {len(rows)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
