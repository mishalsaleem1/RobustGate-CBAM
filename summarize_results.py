"""Display measured aggregate results from the released experiment CSV.

This script reads existing results; it does not train or retest a model.
"""
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent

def main():
    with (HERE / "results" / "ablation_table.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{'Experiment':29} {'Accuracy':>8} {'Macro-F1':>9} {'Rare recall':>12} {'AUC':>8}")
    for r in rows:
        print(f"{r['experiment']:29} {float(r['accuracy']):8.2f} {float(r['macro_f1']):9.2f} "
              f"{float(r['minority_recall']):12.2f} {float(r['auc']):8.2f}")

if __name__ == "__main__":
    main()
