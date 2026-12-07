"""R2 structural-bias slicing from frozen terminal-eval outputs only.

Reviewer R2 asks whether dataset structure drives the localization results.
This script re-groups FROZEN per-email score maps along three structural
variables -- email length, rule intensity, and the pre-registered annotation
stratum -- and reports per-slice GT localization. No model is trained or
re-run, no hyperparameter or model choice depends on the output, and the
slice cuts were frozen from structural distributions before any model
outcome was computed on the slices.

Score-map provenance (must match Table 1 exactly, see m_table_data.py):
  Sparse ABMIL : experiments/final_gt_eval.json gt_scores, "final [seed*]"
                 (lambda_rule=1.0 production checkpoints; the Table-1 row)
  ABMIL        : experiments/gt_scores.json "ABMIL (CNN) [seed*]"
  AI2TALE      : experiments/m1_faithful_gt_scores.json (faithful port)
  Rules-only / Snorkel : gt_scores.json
  BERT-ABMIL / Sparse BERT-ABMIL : three seed maps per row, identical to
                 m_table_data.py (R5): seed 42 from gt_scores.json (the frozen
                 August member, bit-exact vs gt_localization_results_strict.json)
                 plus seeds 123/456 from bert_seed_extension/gt_scores.json
The lambda=3.0 "Sparse ABMIL (Ours) [seed*]" caches in gt_scores.json are the
prior-heavy anchor and are deliberately NOT used (m_table_data.py marks the
old Ours rows broken/superseded); an initial draft of this script used them
and was discarded before any paper number was written.

Aggregation follows the Table-1 paired-marker convention: seed score maps are
averaged per email position, then per-email metrics are computed on the
averaged map (loc_avg / vs_ours in main_table_data.json; full-set P@1
0.5099 Sparse vs 0.4505 ABMIL).

Pre-registered cuts (202 gold-positive emails, structural distributions
only, 2026-12-06):
  length      : short <=4 (75), medium 5-8 (69), long >=9 (58)
  intensity   : mean frozen Rules-only score per email, tertile edges
                0.739 / 0.857 (67 / 66 / 69)
  stratum     : high/mid/low_spearman, misclassified, supplement (gold CSV)

Inclusion rule (pre-registered): enters the paper only if the
Sparse-minus-ABMIL P@1 gap is non-negative in >=5/6 length/intensity cells
and no cell paired 95% CI lower bound is below -0.10. Null/underpowered
cells are reported honestly.

Output: experiments/r2_structural_slices.json
"""
import json
import os
import sys

import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.evaluate_sentence_localization import (  # noqa: E402
    load_gold, gold_sets, email_metrics, KS_DEFAULT)

GOLD_CSV = os.path.join(project_root, "experiments", "agent_annotation",
                        "exports", "gold_final.csv")
GT_SCORES = os.path.join(project_root, "experiments", "gt_scores.json")
FINAL = os.path.join(project_root, "experiments", "final_gt_eval.json")
FAITH = os.path.join(project_root, "experiments",
                     "m1_faithful_gt_scores.json")
OUT = os.path.join(project_root, "experiments",
                   "r2_structural_slices.json")

LENGTH_CUTS = [(0, 4, "short (<=4)"), (5, 8, "medium (5-8)"),
               (9, 10**6, "long (>=9)")]
INTENSITY_EDGES = (0.739, 0.857)
BOOT_B = 10000
BOOT_SEED = 20261206
METRICS = ("p@1", "p@3", "r@3", "k@90", "mean_gold_rank")

SPARSE_SEEDS = ["final [seed123]", "final [seed456]", "final [seed789]"]
ABMIL_SEEDS = ["ABMIL (CNN) [seed123]", "ABMIL (CNN) [seed456]",
               "ABMIL (CNN) [seed789]"]
FAITH_SEEDS = ["AI2TALE-faithful [seed123]",
               "AI2TALE-faithful [seed456]",
               "AI2TALE-faithful [seed789]"]
SINGLE_MAP_ROWS = ["Rules-only", "Snorkel"]
# R5: BERT rows are three-seed families, same maps as m_table_data.py
# (seed 42 = frozen August member in gt_scores.json; 123/456 in the extension).
BERT_FAMILIES = {
    "BERT-ABMIL": ("bert_abmil", "BERT-ABMIL"),
    "Sparse BERT-ABMIL": ("sparse_bert", "Sparse BERT-ABMIL"),
}
EXT = os.path.join(project_root, "experiments", "bert_seed_extension")


def candidate_vectors(score_maps, gsets, eids):
    """Align raw score maps onto gold candidate positions; return per-email
    candidate-space vectors for every input map."""
    aligned = [{} for _ in score_maps]
    for eid in eids:
        cands = gsets[eid]["candidates"]
        for i, sm in enumerate(score_maps):
            raw = sm.get(str(eid), sm.get(eid))
            w_full = np.asarray(raw, dtype=float)
            w = np.zeros(len(cands))
            for j, s in enumerate(cands):
                if s < len(w_full):
                    w[j] = w_full[s]
            aligned[i][eid] = w
    return aligned


def metrics_on_maps(aligned_maps, gsets, eids, average_seeds=False):
    """Per-email metrics. If average_seeds, average the vectors first
    (Table-1 loc_avg convention); else return one per-email dict per map."""
    if average_seeds:
        avg = {eid: np.mean([m[eid] for m in aligned_maps], axis=0)
               for eid in eids}
        out = {}
        for eid in eids:
            gold_re = {j for j, s in enumerate(gsets[eid]["candidates"])
                       if s in gsets[eid]["gold_y"]}
            out[eid] = email_metrics(avg[eid], gold_re, KS_DEFAULT)
        return out
    per_map = []
    for am in aligned_maps:
        pe = {}
        for eid in eids:
            gold_re = {j for j, s in enumerate(gsets[eid]["candidates"])
                       if s in gsets[eid]["gold_y"]}
            pe[eid] = email_metrics(am[eid], gold_re, KS_DEFAULT)
        per_map.append(pe)
    return per_map


def cell_mean(per_email, key, eids):
    vals = [per_email[e][key] for e in eids if key in per_email.get(e, {})]
    return float(np.mean(vals)) if vals else None


def paired_ci(avg_a, avg_b, key, eids):
    eids = [e for e in eids if key in avg_a.get(e, {})
            and key in avg_b.get(e, {})]
    if len(eids) < 3:
        return None
    d = np.array([avg_a[e][key] - avg_b[e][key] for e in eids])
    rng = np.random.default_rng(BOOT_SEED)
    boots = d[rng.integers(0, d.size, size=(BOOT_B, d.size))].mean(axis=1)
    return {"mean": float(d.mean()),
            "ci": [float(np.percentile(boots, 2.5)),
                   float(np.percentile(boots, 97.5))],
            "n": len(eids)}


def main():
    gold = load_gold([GOLD_CSV])
    gsets = gold_sets(gold["labels"], mode="strict")
    eids = sorted(e for e, g in gsets.items() if g["gold_y"])
    assert len(eids) == 202, len(eids)

    old = json.load(open(GT_SCORES))
    final = json.load(open(FINAL))
    faith_raw = json.load(open(FAITH))
    # Faithful AI2TALE entries nest the map under "gt_scores".
    faith = {k: faith_raw[k]["gt_scores"] for k in FAITH_SEEDS}

    rows = {}
    # Three-seed families: averaged map (primary) + per-seed metrics.
    for name, source, keys in [
            ("Sparse ABMIL (Ours)", final["gt_scores"], SPARSE_SEEDS),
            ("ABMIL (CNN)", old, ABMIL_SEEDS),
            ("AI2TALE", faith, FAITH_SEEDS)]:
        aligned = candidate_vectors([source[k] for k in keys], gsets, eids)
        rows[name] = {
            "avg": metrics_on_maps(aligned, gsets, eids, average_seeds=True),
            "per_seed": metrics_on_maps(aligned, gsets, eids),
            "seed_keys": keys,
        }
    for name in SINGLE_MAP_ROWS:
        aligned = candidate_vectors([old[name]], gsets, eids)
        rows[name] = {"avg": metrics_on_maps(
            aligned, gsets, eids, average_seeds=True),
            "per_seed": [], "seed_keys": []}
    for name, (family, old_key) in BERT_FAMILIES.items():
        maps = [old[old_key]]
        for seed in (123, 456):
            with open(os.path.join(
                    EXT, f"{family}_seed{seed}", "gt_scores.json")) as f:
                maps.append(json.load(f))
        aligned = candidate_vectors(maps, gsets, eids)
        rows[name] = {
            "avg": metrics_on_maps(aligned, gsets, eids,
                                   average_seeds=True),
            "per_seed": metrics_on_maps(aligned, gsets, eids),
            "seed_keys": ["seed42 (gt_scores.json)", "seed123", "seed456"],
        }

    # Full-set sanity against frozen main_table_data loc_avg values.
    sp_all = cell_mean(rows["Sparse ABMIL (Ours)"]["avg"], "p@1", eids)
    ab_all = cell_mean(rows["ABMIL (CNN)"]["avg"], "p@1", eids)
    assert abs(sp_all - 0.5099009900990099) < 1e-12, sp_all
    assert abs(ab_all - 0.4504950495049505) < 1e-12, ab_all

    # Structural variables (frozen, no model outcomes).
    rules = old["Rules-only"]
    struct = {}
    for eid in eids:
        n = len(gsets[eid]["candidates"])
        w = np.asarray(rules[str(eid)], dtype=float)[:n]
        struct[eid] = {"n_sentences": n,
                       "rule_intensity": float(w.mean()),
                       "stratum": gold["strata"].get(eid, "")}

    cells = {}
    for lo, hi, name in LENGTH_CUTS:
        cells[f"length: {name}"] = [
            e for e in eids if lo <= struct[e]["n_sentences"] <= hi]
    lo_e, hi_e = INTENSITY_EDGES
    cells["rule intensity: low (<=0.739)"] = [
        e for e in eids if struct[e]["rule_intensity"] <= lo_e]
    cells["rule intensity: mid (0.739-0.857)"] = [
        e for e in eids if lo_e < struct[e]["rule_intensity"] <= hi_e]
    cells["rule intensity: high (>0.857)"] = [
        e for e in eids if struct[e]["rule_intensity"] > hi_e]
    for s in sorted({struct[e]["stratum"] for e in eids}):
        cells[f"stratum: {s}"] = [e for e in eids if struct[e]["stratum"] == s]

    report = {
        "generated": "2026-12-06",
        "source_script": "experiments/scripts/m_r2_slices.py",
        "inputs": {
            "sparse_abmil": "final_gt_eval.json gt_scores (lambda=1.0 production)",
            "abmil_and_singletons": "gt_scores.json",
            "bert_seed123_456": "bert_seed_extension/*/gt_scores.json (R5)",
            "ai2tale": "m1_faithful_gt_scores.json",
            "gold": "agent_annotation/exports/gold_final.csv",
        },
        "convention": "seed maps averaged per email, then metrics "
                      "(main_table_data loc_avg/vs_ours convention)",
        "preregistered_cuts": {
            "length": ["<=4", "5-8", ">=9"],
            "rule_intensity_tertile_edges": list(INTENSITY_EDGES),
            "bootstrap": {"b": BOOT_B, "seed": BOOT_SEED},
            "inclusion_rule": "P@1 Sparse-ABMIL minus ABMIL non-negative "
                              "in >=5/6 length/intensity cells and no CI "
                              "lower bound below -0.10",
        },
        "full_set_sanity": {
            "sparse_p@1_loc_avg": sp_all,
            "abmil_p@1_loc_avg": ab_all,
            "matches_main_table_data": True,
        },
        "n_gold_positive": len(eids),
        "cells": {},
    }

    for cell_name, cell_eids in cells.items():
        entry = {"n": len(cell_eids)}
        for rname, rdata in rows.items():
            entry[rname] = {
                m: cell_mean(rdata["avg"], m, cell_eids)
                for m in ("p@1", "r@3", "k@90")}
            if rdata["per_seed"]:
                entry[rname]["seed_p@1"] = [
                    cell_mean(pe, "p@1", cell_eids)
                    for pe in rdata["per_seed"]]
        entry["sparse_minus_abmil_p@1"] = paired_ci(
            rows["Sparse ABMIL (Ours)"]["avg"],
            rows["ABMIL (CNN)"]["avg"], "p@1", cell_eids)
        entry["sparse_minus_abmil_k90"] = paired_ci(
            rows["Sparse ABMIL (Ours)"]["avg"],
            rows["ABMIL (CNN)"]["avg"], "k@90", cell_eids)
        report["cells"][cell_name] = entry

    six = [n for n in report["cells"]
           if n.startswith(("length:", "rule intensity:"))]
    nonneg = sum(1 for n in six
                 if report["cells"][n]["sparse_minus_abmil_p@1"]["mean"] >= 0)
    worst_lb = min(report["cells"][n]["sparse_minus_abmil_p@1"]["ci"][0]
                   for n in six)
    report["inclusion_check"] = {
        "nonneg_cells": f"{nonneg}/6",
        "worst_ci_lower_bound": worst_lb,
        "material_reversal": worst_lb < -0.10,
        "enters_paper": nonneg >= 5 and worst_lb >= -0.10,
    }

    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)

    print(f"{'cell':<34s}{'n':>4s}{'sp P@1':>9s}{'ab P@1':>9s}"
          f"{'gap':>8s}  {'95% CI':<17s}{'sp k@90':>9s}{'ab k@90':>9s}")
    for name, c in report["cells"].items():
        g = c["sparse_minus_abmil_p@1"]
        ci = f"[{g['ci'][0]:+.3f},{g['ci'][1]:+.3f}]"
        print(f"{name:<34s}{c['n']:>4d}"
              f"{c['Sparse ABMIL (Ours)']['p@1']:>9.3f}"
              f"{c['ABMIL (CNN)']['p@1']:>9.3f}{g['mean']:>+8.3f}  {ci:<17s}"
              f"{c['Sparse ABMIL (Ours)']['k@90']:>9.2f}"
              f"{c['ABMIL (CNN)']['k@90']:>9.2f}")
    print("\ninclusion:", json.dumps(report["inclusion_check"], indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
