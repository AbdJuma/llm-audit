# -*- coding: utf-8 -*-
import argparse
import json
from pathlib import Path

def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="outputs_e3")
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir

    all_path = out_dir / "all_metrics.json"
    if not all_path.exists():
        raise FileNotFoundError(f"Missing: {all_path}")

    allm = load_json(all_path)

    order = [
        "Full Training",
        "Retrain (R only)",
        "Influence-PEFT (No Audit)",
        "AuditableLLM (Audit)",
    ]

    rows = []
    for k in order:
        m = allm[k]["mean"]
        rows.append({
            "Method": k,
            "AUC": m["auc"],
            "Attack Acc": m["attack_acc"],
            "Advantage": m["advantage"],
        })

    print("\nE3 Summary (Table-8-like) - Markdown\n")
    print("| Method | ROC-AUC | Attack Acc | Advantage |")
    print("|---|---:|---:|---:|")
    for r in rows:
        print(f"| {r['Method']} | {fmt(r['AUC'])} | {fmt(r['Attack Acc'])} | {fmt(r['Advantage'])} |")

    print("\nE3 Summary (Table-8-like) - LaTeX\n")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{lccc}")
    print(r"\hline")
    print(r"Method & ROC-AUC & Attack Acc. & Advantage \\")
    print(r"\hline")
    for r in rows:
        print(f"{r['Method']} & {fmt(r['AUC'])} & {fmt(r['Attack Acc'])} & {fmt(r['Advantage'])} \\\\")
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\caption{E3 loss-based membership inference on the forget set. Lower values indicate weaker membership inference (closer to random guessing).}")
    print(r"\label{tab:e3-results}")
    print(r"\end{table}")

if __name__ == "__main__":
    main()

