# AuditableLLM (Local Reproduction) — E0–E3 Experimental Suite

This repository provides a **local, reproducible implementation** of the **AuditableLLM** experimental pipeline (E0–E3) with an emphasis on **auditability**, **tamper-evidence**, and **measurement rigor** suitable for **PhD-level research workflows**.

> **Scope**  
> - The code is designed to run **locally** (CPU-first; GPU optional).  
> - Results should match the **expected trends** reported in the paper, while absolute timings vary by hardware.  
> - The implementation is intentionally modular so you can extend it to additional models/datasets/attacks.

---

## What This Implements

### E0 — Technical Integrity + Audit Efficiency
- **Hash-chain-backed audit log** (JSONL records)
- **Tamper detection** against:
  - record deletion
  - record reordering
  - digest corruption
- Runtime/storage overhead measurement:
  - baseline loop vs audited loop
  - raw & gzip log size
  - offline verification cost

### E1 — Audited Fine-Tuning (LoRA)
- **LoRA fine-tuning** on a structured MovieLens prompt task
- Runs in two modes:
  1) **No-audit** (baseline LoRA)
  2) **Audited** (hash-chained audit manifest per optimizer step)
- Outputs machine-readable `metrics.json` and prints **Table-style (Markdown/LaTeX)** summaries.

### E2 — Unlearning (Retain/Forget) + Audited Unlearning
- Train on **R+F**, then unlearn **F** using an **influence-style PEFT correction**
- Compare four conditions:
  1) **Full (R+F)**
  2) **Retrain (R only)**
  3) **Influence-PEFT (No Audit)**
  4) **AuditableLLM (Audit)** (same unlearning step + audit manifest)
- Reports:
  - Acc(R), Macro-F1(R)
  - Acc(F) (lower indicates stronger forgetting)

### E3 — Membership Inference Robustness (Loss-based MIA)
- **Loss-based membership inference** attack:
  - Members: forget set **F**
  - Non-members: held-out **test** split
  - Score: **-per-example loss**
  - Threshold selected via calibration split
- Reports:
  - **ROC-AUC**
  - **Attack accuracy**
  - **Advantage** (TPR − FPR)
- Evaluated across multiple randomized runs.

---

## Repository Layout

```text
llm-audit/
  auditablellm-e0/
    e0.py
    data/
    outputs/
  auditablellm-e1/
    e1.py
    summarize_e1.py
    outputs_e1/
  auditablellm-e2/
    e2.py
    summarize_e2.py
    outputs_e2/
  auditablellm-e3/
    e3.py
    summarize_e3.py
    outputs_e3/
