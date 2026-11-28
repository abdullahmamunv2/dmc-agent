"""Fail if the declared winner was not chosen by the protocol's selection rule.

Usage: python selection_rule.py candidates.json
candidates.json: {"winner": "<name>", "candidates": [
    {"name", "family", "val_rmse", "test_rmse" (optional), "plsr_max_lv" (PLSR only),
     "tuning_trials"}]}

Checks:
- the winner has the lowest val_rmse (ties within 1e-9 allowed);
- if any candidate has a lower test_rmse than the winner, that is fine, and
  is printed so nobody is tempted to switch;
- every PLSR candidate searched at least 30 latent variables;
- every family had the same number of tuning trials.
Exit 1 on any failure.
"""
import json
import sys


def main():
    d = json.load(open(sys.argv[1]))
    c = d["candidates"]
    fails = []
    best = min(c, key=lambda x: x["val_rmse"])
    win = next((x for x in c if x["name"] == d["winner"]), None)
    if win is None:
        fails.append(f"winner {d['winner']!r} is not a candidate")
    elif win["val_rmse"] > best["val_rmse"] + 1e-9:
        fails.append(f"winner {win['name']} has val RMSE {win['val_rmse']:.4f}; "
                     f"{best['name']} has {best['val_rmse']:.4f}. Winner was not picked on validation.")
    for x in c:
        if x.get("family", "").lower() == "plsr" and x.get("plsr_max_lv", 0) < 30:
            fails.append(f"{x['name']} searched only {x.get('plsr_max_lv')} LVs (need >= 30)")
    budgets = {x["name"]: x.get("tuning_trials") for x in c}
    if len(set(budgets.values())) > 1:
        fails.append(f"unequal tuning budgets: {budgets}")
    if win is not None and "test_rmse" in win:
        lower = [x["name"] for x in c if x.get("test_rmse", 9) < win["test_rmse"]]
        if lower:
            print(f"note: lower test RMSE than the winner: {lower} (test is not a selection set)")
    for f in fails:
        print("FAIL", f)
    print("ok" if not fails else f"{len(fails)} failure(s)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
