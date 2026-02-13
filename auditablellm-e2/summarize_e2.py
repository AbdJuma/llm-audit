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
    ap.add_argument("--out_dir", type=str, default="outputs_e2")
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir

    paths = {
        "Full Training (R+F)": out_dir / "full" / "metrics.json",
        "Retrain (R only)": out_dir / "retrain" / "metrics.json",
        "Influence-PEFT (No Audit)": out_dir / "influence_noaudit" / "metrics.json",
        "AuditableLLM (Audit)": out_dir / "influence_audit" / "metrics.json",
    }

    rows = []
    for name, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")
        m = load_json(p)
        rows.append({
            "Condition": name,
            "Acc(R)": m.get("acc_retain"),
            "Macro-F1(R)": m.get("macro_f1_retain"),
            "Acc(F)": m.get("acc_forget"),
        })

    print("\nE2 Summary (Table-7-like) - Markdown\n")
    print("| Condition | Acc(R) | Macro-F1(R) | Acc(F) |")
    print("|---|---:|---:|---:|")
    for r in rows:
        print(f"| {r['Condition']} | {fmt(r['Acc(R)'])} | {fmt(r['Macro-F1(R)'])} | {fmt(r['Acc(F)'])} |")

    print("\nE2 Summary (Table-7-like) - LaTeX\n")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{lccc}")
    print(r"\hline")
    print(r"Condition & Acc.(R) & Macro-F1(R) & Acc.(F) \\")
    print(r"\hline")
    for r in rows:
        print(f"{r['Condition']} & {fmt(r['Acc(R)'])} & {fmt(r['Macro-F1(R)'])} & {fmt(r['Acc(F)'])} \\\\")
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\caption{E2 unlearning results on retain set R (Accuracy, Macro-F1) and forget set F (Accuracy). Lower Acc(F) indicates stronger forgetting.}")
    print(r"\label{tab:e2-results}")
    print(r"\end{table}")

if __name__ == "__main__":
    main()

