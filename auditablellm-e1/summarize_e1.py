# -*- coding: utf-8 -*-
import argparse
import json
from pathlib import Path

def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def fmt(x, nd=4):
    if x is None:
        return "-"
    return f"{x:.{nd}f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="outputs_e1")
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir

    no_audit_path = out_dir / "no_audit" / "metrics.json"
    audited_path  = out_dir / "audited" / "metrics.json"

    if not no_audit_path.exists():
        raise FileNotFoundError(f"Missing: {no_audit_path}")
    if not audited_path.exists():
        raise FileNotFoundError(f"Missing: {audited_path}")

    na = load_json(no_audit_path)
    au = load_json(audited_path)

    # Base row: use "val_before" from no_audit run (LoRA untrained ~= base)
    base_acc = na["val_before"]["acc"]
    base_f1  = na["val_before"]["macro_f1"]

    rows = [
        {
            "Condition": "Base (no training)",
            "Audit": "No",
            "Val Acc": base_acc,
            "Val Macro-F1": base_f1,
            "Train time (s)": None,
        },
        {
            "Condition": "LoRA (No Audit)",
            "Audit": "No",
            "Val Acc": na["val_after"]["acc"],
            "Val Macro-F1": na["val_after"]["macro_f1"],
            "Train time (s)": na.get("train_wall_time_sec"),
        },
        {
            "Condition": "AuditableLLM (Audit)",
            "Audit": "Yes",
            "Val Acc": au["val_after"]["acc"],
            "Val Macro-F1": au["val_after"]["macro_f1"],
            "Train time (s)": au.get("train_wall_time_sec"),
        },
    ]

    # Markdown table
    print("\nE1 Summary (Table-6-like) - Markdown\n")
    print("| Condition | Audit | Val Acc | Val Macro-F1 | Train time (s) |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['Condition']} | {r['Audit']} | {fmt(r['Val Acc'])} | {fmt(r['Val Macro-F1'])} | "
            f"{('-' if r['Train time (s)'] is None else fmt(r['Train time (s)'], nd=2))} |"
        )

    # LaTeX table
    print("\nE1 Summary (Table-6-like) - LaTeX\n")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{lcccc}")
    print(r"\hline")
    print(r"Condition & Audit & Val. Acc. & Val. Macro-F1 & Train Time (s) \\")
    print(r"\hline")
    for r in rows:
        t = "-" if r["Train time (s)"] is None else fmt(r["Train time (s)"], nd=2)
        print(
            f"{r['Condition']} & {r['Audit']} & {fmt(r['Val Acc'])} & {fmt(r['Val Macro-F1'])} & {t} \\\\"
        )
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\caption{E1 auditable fine-tuning results (validation Accuracy and Macro-F1) comparing base, LoRA without audit, and audited LoRA.}")
    print(r"\label{tab:e1-results}")
    print(r"\end{table}")

if __name__ == "__main__":
    main()
