"""Camera-ready seed extension for the production BERT rows (ICMLC R5).

Background: Table 1's BERT-ABMIL and Sparse BERT rows are single August-2026
runs (seed 42, flagged with the double-dagger note). The CNN family, AI2TALE
and the frozen replication pipeline already use three seeds. This script
adds seeds 123 and 456 under the FROZEN production recipes, keeping the
seed-42 artifacts untouched as one of the three reported members.

Integrity rules (same as the rest of the project):
  * No model / hyperparameter / seed selection against GT. Seeds 123 and 456
    were chosen before running; every run is reported and archived.
  * Identical recipe to the seed-42 runs: same model classes, config values,
    10 epochs, best-test-accuracy checkpoint selection, inference tau=0.1.
  * Nothing in experiments/sparse_bert/ or experiments/archive/bert_abmil/
    is overwritten; all outputs land in experiments/bert_seed_extension/.
  * GT is used only as a terminal evaluation (strict mode, gold_final.csv).
  * The frozen seed-42 checkpoints are re-evaluated (never retrained) under
    this driver's uniform protocol so the three members of each row share
    one code path; the legacy archived JSON values are retained verbatim
    inside the seed42 result as legacy_archive_email_metrics.

MPS -> run with sandbox disabled.

Usage:
  python experiments/scripts/m_bert_seed_extension.py --smoke          # 1 epoch, dir *_smoke
  python experiments/scripts/m_bert_seed_extension.py                  # full 4 runs + seed42 reeval
  python experiments/scripts/m_bert_seed_extension.py --reeval42-only
  python experiments/scripts/m_bert_seed_extension.py --aggregate-only
"""

import argparse
import importlib.util
import json
import os
import random
import sys
import time

import numpy as np
import torch

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.baselines.bert_abmil import (
    BertABMIL, BertSentenceEncoder, create_bert_dataloaders,
)
from src.dataset import create_dataloaders
from src.evaluate_sentence_localization import evaluate_scores, load_gold

OUT_ROOT = os.path.join(project_root, "experiments", "bert_seed_extension")
GOLD_CSV = os.path.join(project_root,
                        "experiments", "agent_annotation", "exports", "gold_final.csv")
NEW_SEEDS = [123, 456]
# Frozen August-2026 single-run members, never retrained or overwritten.
SEED42_GT_STRICT = os.path.join(
    project_root, "experiments", "gt_localization_results_strict.json")
SEED42_EMAIL = {
    "bert_abmil": os.path.join(
        project_root, "experiments", "archive", "bert_abmil", "results.json"),
    "sparse_bert": os.path.join(
        project_root, "experiments", "sparse_bert", "results.json"),
}


def _load_script_module(name, relpath):
    path = os.path.join(project_root, relpath)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _set_seed(seed):
    """Same three RNG calls as run_sparse_bert.py's frozen recipe."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _base_config():
    import yaml
    with open(os.path.join(project_root, "experiments", "configs", "defaults.yaml")) as f:
        return yaml.safe_load(f)


def evaluate_plain_bert_email(model, test_loader, config, device):
    """Email metrics for plain BertABMIL.

    AUPRC/F1 follow run_sparse_bert.evaluate_sparse_bert (sigmoid logits on
    the full 8k test set, F1 threshold 0.5). The entropy convention follows
    the project-wide canonical src.evaluate.compute_attention_entropy used
    for the CNN rows: every test email enters the denominator, and emails
    with at least one valid sentence contribute their Shannon entropy
    (single-sentence emails contribute H=0). This deliberately differs from
    evaluate_sparse_bert, whose n_valid>=2 filter reproduces the frozen
    Sparse BERT archive value bit-for-bit; the plain-BERT frozen archive
    entropy (1.0672, May-2026 producer script since deleted) is closest to
    the all-email convention. Spearman uses the evaluate_sparse_bert
    per-email phishing-only convention for archival completeness; it is
    NOT aggregated into the paper tables (Table 1 has no Spearman column,
    and the legacy 0.9423 is unreproducible from surviving code -- see
    seed_extension_summary.json protocol notes).
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import precision_recall_curve, auc, f1_score

    from src.rules import batch_score, load_keywords

    keywords_path = config.get("keywords_file", "phishingdata/kwords_stem.json")
    if not os.path.isabs(keywords_path):
        keywords_path = os.path.join(project_root, keywords_path)
    keywords = load_keywords(keywords_path) if os.path.exists(keywords_path) else None

    model.eval()
    all_scores, all_labels = [], []
    correlations = []
    entropy_sum = 0.0
    total_emails = 0
    with torch.no_grad():
        for batch in test_loader:
            labels = batch["label"].to(device)
            sent_lengths = batch["sent_lengths"].to(device)
            raw_sentences = batch["raw_sentences"]
            output, attn_weights, _ = model(raw_sentences, sent_lengths)
            all_scores.extend(torch.sigmoid(output).cpu().numpy()
                              .flatten().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            B = attn_weights.shape[0]
            for b in range(B):
                total_emails += 1
                sl = sent_lengths[b]
                n_valid = int((sl > 0).sum().item())
                if n_valid == 0:
                    continue  # counted in the denominator, contributes 0
                attn_b = attn_weights[b, :n_valid].cpu().numpy()
                p = attn_b / (attn_b.sum() + 1e-10)
                entropy_sum += float(-(p * np.log(p + 1e-10)).sum())
                if n_valid < 2:
                    continue
                if labels[b].item() == 1 and keywords and len(set(attn_b)) >= 2:
                    rule_b = batch_score([raw_sentences[b]], keywords)[0, :n_valid]
                    if len(set(rule_b)) >= 2:
                        corr, _ = spearmanr(attn_b, rule_b)
                        if not np.isnan(corr):
                            correlations.append(corr)

    precision, recall, _ = precision_recall_curve(all_labels, all_scores)
    preds = [1 if s > 0.5 else 0 for s in all_scores]
    return {
        "email_auprc": float(auc(recall, precision)),
        "email_f1": float(f1_score(all_labels, preds, zero_division=0)),
        "spearman_corr": float(np.mean(correlations)) if correlations else 0.0,
        "attention_entropy": float(entropy_sum / total_emails) if total_emails else 0.0,
    }


def _extract_gt_scores(model, kind, test_loader, wanted_ids, device):
    """Mirror run_gt_evaluation._forward_weights over the general loader."""
    scores = {}
    remaining = set(wanted_ids)
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            sent_lengths = batch["sent_lengths"].to(device)
            raw_sentences = batch["raw_sentences"]
            if kind == "bert":
                _, attn_w, _ = model(raw_sentences, sent_lengths)
            elif kind == "bert_sparse":
                _, attn_w, _, _ = model(raw_sentences, sent_lengths,
                                        temperature=0.1)
            else:
                raise ValueError(kind)
            attn_w = attn_w.detach().cpu().numpy().astype(np.float64)
            for b, eid in enumerate(batch["idx"]):
                if eid not in remaining:
                    continue
                n_raw = len(raw_sentences[b])
                scores[eid] = attn_w[b, :n_raw].tolist()
                remaining.discard(eid)
            if not remaining:
                break
    if remaining:
        raise RuntimeError(f"missing GT scores for {len(remaining)} emails")
    return scores


def run_one(model_key, seed, epochs, smoke, device, gold, wanted_ids):
    tag = f"{model_key}_seed{seed}" + ("_smoke" if smoke else "")
    run_dir = os.path.join(OUT_ROOT, tag)
    os.makedirs(run_dir, exist_ok=True)
    result_path = os.path.join(run_dir, "results.json")
    if os.path.exists(result_path):
        print(f"[{tag}] results.json exists, skipping (delete to rerun)")
        return json.load(open(result_path))

    _set_seed(seed)
    config = _base_config()
    config["save_dir"] = run_dir
    config["epochs"] = epochs

    train_loader, bert_test_loader = create_bert_dataloaders(config)

    t0 = time.time()
    if model_key == "bert_abmil":
        from src.baselines.bert_abmil import train_bert_abmil
        model = BertABMIL(
            attention_hidden=config.get("attention_hidden", 64),
            classifier_hidden=config.get("classifier_hidden", [128, 64]),
        ).to(device)
        train_bert_abmil(model, train_loader, bert_test_loader, config, device)
        ckpt = torch.load(os.path.join(run_dir, "bert_abmil_best_model.pt"),
                          map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        email_metrics = evaluate_plain_bert_email(
            model, bert_test_loader, config, device)
        kind = "bert"
    elif model_key == "sparse_bert":
        rs = _load_script_module(
            "run_sparse_bert",
            os.path.join("experiments", "scripts", "run_sparse_bert.py"))
        # Exact production flags from run_sparse_bert.main() defaults.
        config["lambda_rule"] = 3.0
        config["lambda_sparse"] = 0.1
        config["temperature_init"] = 1.0
        config["temperature_min"] = 0.1
        config["temperature_decay"] = 0.95
        model = rs.SparseBertABMIL(
            attention_hidden=config.get("attention_hidden", 64),
            classifier_hidden=config.get("classifier_hidden", [128, 64]),
        ).to(device)
        rs.train_sparse_bert(model, train_loader, bert_test_loader,
                             config, device)
        ckpt = torch.load(os.path.join(run_dir, "sparse_bert_best_model.pt"),
                          map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        email_metrics = rs.evaluate_sparse_bert(
            model, bert_test_loader, config, device)
        kind = "bert_sparse"
    else:
        raise ValueError(model_key)
    train_minutes = (time.time() - t0) / 60.0
    print(f"[{tag}] training {train_minutes:.1f} min")

    # Terminal GT evaluation through the same general loader/harness the
    # historical seed-42 GT numbers used (strict mode).
    _, gt_loader = create_dataloaders(config)
    gt_scores = _extract_gt_scores(model, kind, gt_loader, wanted_ids, device)
    with open(os.path.join(run_dir, "gt_scores.json"), "w") as f:
        json.dump(gt_scores, f)
    gt_summary = evaluate_scores(gt_scores, gold, mode="strict",
                                  bootstrap=True)
    gt_summary.pop("_per_email", None)  # keep the JSON compact

    result = {
        "model": model_key,
        "seed": seed,
        "smoke": smoke,
        "epochs": epochs,
        "recipe": "frozen production recipe (see m_bert_seed_extension.py)",
        "train_minutes": round(train_minutes, 2),
        "checkpoint_epoch": ckpt.get("epoch"),
        "email_metrics": email_metrics,
        "gt_strict": gt_summary,
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{tag}] saved {result_path}")
    return result


def reeval_seed42(model_key, device, gold, wanted_ids):
    """Re-evaluate the frozen seed-42 checkpoint under this driver's code
    paths (no retraining) so all three members of a row share one protocol.

    The archived August/May-2026 JSONs are never modified; their email
    metrics are copied verbatim into ``legacy_archive_email_metrics`` for
    provenance. GT values are taken from the frozen strict-mode JSON (the
    driver's extraction path reproduces them bit-for-bit, verified
    separately). The sparse-BERT archive email metrics themselves
    reproduce bit-exactly under evaluate_sparse_bert.
    """
    tag = f"{model_key}_seed42"
    run_dir = os.path.join(OUT_ROOT, tag)
    os.makedirs(run_dir, exist_ok=True)
    result_path = os.path.join(run_dir, "results.json")
    if os.path.exists(result_path):
        print(f"[{tag}] results.json exists, skipping (delete to rerun)")
        return json.load(open(result_path))

    config = _base_config()
    strict = json.load(open(SEED42_GT_STRICT))
    label = {"bert_abmil": "BERT-ABMIL",
             "sparse_bert": "Sparse BERT-ABMIL"}[model_key]
    legacy_email = json.load(open(SEED42_EMAIL[model_key]))

    if model_key == "bert_abmil":
        ckpt_rel = "experiments/archive/bert_abmil/bert_abmil_best_model.pt"
        model = BertABMIL(
            attention_hidden=config.get("attention_hidden", 64),
            classifier_hidden=config.get("classifier_hidden", [128, 64]),
        ).to(device)
        ckpt = torch.load(os.path.join(project_root, ckpt_rel),
                          map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.eval()
        _, bert_test_loader = create_bert_dataloaders(config)
        email_metrics = evaluate_plain_bert_email(
            model, bert_test_loader, config, device)
    elif model_key == "sparse_bert":
        rs = _load_script_module(
            "run_sparse_bert",
            os.path.join("experiments", "scripts", "run_sparse_bert.py"))
        ckpt_rel = "experiments/sparse_bert/sparse_bert_best_model.pt"
        model = rs.SparseBertABMIL(
            attention_hidden=config.get("attention_hidden", 64),
            classifier_hidden=config.get("classifier_hidden", [128, 64]),
        ).to(device)
        ckpt = torch.load(os.path.join(project_root, ckpt_rel),
                          map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.eval()
        _, bert_test_loader = create_bert_dataloaders(config)
        email_metrics = rs.evaluate_sparse_bert(
            model, bert_test_loader, config, device)
    else:
        raise ValueError(model_key)

    seed42_gt = strict["results"][label]
    result = {
        "model": model_key,
        "seed": 42,
        "frozen_checkpoint": True,
        "reevaluated_under_driver": True,
        "checkpoint": ckpt_rel,
        "checkpoint_epoch": ckpt.get("epoch"),
        "recipe": "frozen production recipe; re-evaluated, not retrained",
        "email_metrics": email_metrics,
        "gt_strict": {k: seed42_gt[k] for k in GT_KEYS},
        "legacy_archive_email_metrics": legacy_email,
        "provenance": (
            "Seed-42 member of the three-seed row. Email metrics are "
            "recomputed from the frozen checkpoint under "
            "m_bert_seed_extension.py's uniform protocol. The legacy "
            "archive values above remain frozen in their original JSON; "
            "for plain BERT-ABMIL the May-2026 producer script no longer "
            "exists and its spearman/entropy convention is not "
            "reproducible from surviving code, so only AUPRC/F1/entropy "
            "are aggregated (Table 1 has no Spearman column)."
        ),
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{tag}] saved {result_path}")
    return result


# Table 1 metric groups, keyed as printed in the paper.
GT_KEYS = ["p@1", "p@3", "p@5", "r@1", "r@3", "r@5", "k@90",
           "mean_gold_rank"]
EMAIL_KEYS = ["email_auprc", "email_f1", "attention_entropy"]


def aggregate():
    """Combine seed 42 (frozen) with 123/456 (new) into mean/std summaries."""
    strict = json.load(open(SEED42_GT_STRICT))
    name_map = {"bert_abmil": "BERT-ABMIL",
                "sparse_bert": "Sparse BERT-ABMIL"}
    summary = {"protocol": {
        "members": "seed 42 (frozen checkpoint, re-evaluated under this "
                   "driver's uniform protocol; archive JSON retained with "
                   "legacy values) + seeds 123/456 (frozen-recipe "
                   "replications, this script)",
        "std_ddof": 0,
        "gt_mode": "strict",
        "gold": "experiments/agent_annotation/exports/gold_final.csv",
        "aggregated_email_metrics": EMAIL_KEYS,
        "spearman_policy": (
            "spearman_corr is kept in per-run JSONs under the "
            "evaluate_sparse_bert per-email phishing-only convention but is "
            "NOT aggregated: Table 1 has no Spearman column, and the legacy "
            "plain-BERT seed-42 value 0.9423 comes from a since-deleted "
            "May-2026 script and is unreproducible from surviving code "
            "(surviving per-run values under this convention span 0.38-0.45; "
            "the legacy 0.9423 is retained only in the "
            "legacy_archive_email_metrics field of the seed-42 JSON)."
        ),
        "entropy_convention": (
            "plain BERT-ABMIL: all-email Shannon entropy over valid "
            "sentences, every test email in the denominator "
            "(src.evaluate.compute_attention_entropy convention). "
            "Sparse BERT-ABMIL: evaluate_sparse_bert convention "
            "(n_valid>=2), which reproduces its frozen archive bit-exactly."
        ),
    }}
    for model_key, label in name_map.items():
        members = {}
        seed42_gt = strict["results"][label]
        seed42_reeval = json.load(open(os.path.join(
            OUT_ROOT, f"{model_key}_seed42", "results.json")))
        members["seed42"] = {
            "email_metrics": seed42_reeval["email_metrics"],
            "gt_strict": {k: seed42_gt[k] for k in GT_KEYS},
            "frozen": True,
            "reevaluated_under_driver": True,
            "legacy_archive_email_metrics":
                seed42_reeval["legacy_archive_email_metrics"],
        }
        for seed in NEW_SEEDS:
            seed_path = os.path.join(
                OUT_ROOT, f"{model_key}_seed{seed}", "results.json")
            if not os.path.exists(seed_path):
                continue  # interim aggregation before all runs finish
            r = json.load(open(seed_path))
            members[f"seed{seed}"] = {
                "email_metrics": r["email_metrics"],
                "gt_strict": {k: r["gt_strict"][k] for k in GT_KEYS},
                "frozen": False,
            }
        agg = {}
        for k in EMAIL_KEYS:
            vals = np.array([members[m]["email_metrics"][k]
                             for m in members], dtype=float)
            agg[k] = {"mean": float(vals.mean()), "std": float(vals.std()),
                      "values": [float(v) for v in vals]}
        for k in GT_KEYS:
            vals = np.array([members[m]["gt_strict"][k]
                             for m in members], dtype=float)
            agg[k] = {"mean": float(vals.mean()), "std": float(vals.std()),
                      "values": [float(v) for v in vals]}
        summary[model_key] = {"members": members, "mean_std": agg}
    out = os.path.join(OUT_ROOT, "seed_extension_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {out}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch into *_smoke dirs; validation only")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--reeval42-only", action="store_true",
                    help="only re-evaluate the frozen seed-42 checkpoints")
    ap.add_argument("--models", default="bert_abmil,sparse_bert")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate()
        return

    os.makedirs(OUT_ROOT, exist_ok=True)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")
    gold = load_gold([GOLD_CSV])
    wanted_ids = sorted({eid for (eid, _) in gold["labels"]})
    print(f"gold: {gold['n_items']} sentences over {len(wanted_ids)} emails")

    model_keys = [m.strip() for m in args.models.split(",")]
    for model_key in model_keys:
        reeval_seed42(model_key, device, gold, wanted_ids)
    if args.reeval42_only:
        aggregate()
        return

    epochs = 1 if args.smoke else 10
    for model_key in model_keys:
        for seed in NEW_SEEDS:
            run_one(model_key, seed, epochs, args.smoke,
                    device, gold, wanted_ids)

    if not args.smoke:
        aggregate()


if __name__ == "__main__":
    main()
