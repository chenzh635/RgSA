"""Generate experiments/complexity_table_data.json for the ICMLC O3 table.

Parameter counts are read directly from the frozen production checkpoints
(model_state_dict numel), so they describe exactly the models behind
Table 1 rather than default-constructed classes. Wall-clock durations are
copied from the frozen experiments/archive/training_log.json (no new
training runs here).
"""
import json
import os
import sys

import torch

project_root = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, project_root)

CKPTS = {
    "ABMIL": "experiments/archive/abmil_best_model.pt",
    "Sparse ABMIL (ours)": "experiments/archive/sparse_best_model.pt",
    "AI2TALE-faithful": "experiments/archive/ai2tale/ai2tale_best_model.pt",
    "Snorkel": "experiments/archive/snorkel/snorkel_best_model.pt",
    "BERT-ABMIL": "experiments/archive/bert_abmil/bert_abmil_best_model.pt",
    "Sparse BERT (ours)": "experiments/sparse_bert/sparse_bert_best_model.pt",
}


def count_params(relpath):
    path = os.path.join(project_root, relpath)
    try:
        ck = torch.load(path, map_location="cpu")
    except Exception:
        # Local trusted checkpoints that embed numpy arrays need the
        # pre-2.6 unpickler (weights_only default flipped in torch 2.6).
        ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and \
        "model_state_dict" in ck else ck
    total = sum(t.numel() for t in sd.values())
    embedding = sum(t.numel() for k, t in sd.items()
                    if "embedding" in k)
    # BERT family: everything under encoder.bert is the frozen DistilBERT.
    frozen_bert = sum(t.numel() for k, t in sd.items()
                      if k.startswith("encoder.bert."))
    trainable = total - frozen_bert if frozen_bert else total
    probe = next(iter(sd.values())).shape
    return {
        "total": int(total),
        "trainable": int(trainable),
        "cnn_embedding_table": int(embedding) if not frozen_bert else None,
        "frozen_distilbert": int(frozen_bert) if frozen_bert else None,
        "checkpoint_epoch": ck.get("epoch") if isinstance(ck, dict) else None,
        "state_dict_probe_shape": list(probe),
    }


param_counts = {name: count_params(rel) for name, rel in CKPTS.items()}
for name in ("BERT-ABMIL", "Sparse BERT (ours)"):
    c = param_counts[name]
    assert c["frozen_distilbert"] + c["trainable"] == c["total"], name

# Cross-checks against config-constructed classes (dims must match the
# production config: hidden_dim 64, attention_hidden 64).
from src.models.abmil import SparseABMIL
fresh = SparseABMIL(hidden_dim=64, attention_hidden=64,
                    classifier_hidden=[128, 64])
fresh_total = sum(p.numel() for p in fresh.parameters())
assert fresh_total == param_counts["Sparse ABMIL (ours)"]["total"], (
    fresh_total, param_counts["Sparse ABMIL (ours)"]["total"])

data = {
    "generated": "2026-12-06",
    "source_script": "experiments/scripts/m_complexity_table.py",
    "counting_basis": "numel over frozen production checkpoint state dicts",
    "hardware": ("Apple M2 Pro, PyTorch 2.8.0 MPS, 16 GB; batch 32 for all "
                 "rows including BERT, Adam lr=1e-3 wd=1e-4, 10 epochs"),
    "notation": {
        "S": "sentences per email (<=100)",
        "L": "word tokens per sentence (<=50)",
        "L_prime": "subword tokens per sentence (DistilBERT tokenizer)",
        "V": 311774, "d": 150, "D_cnn": 64, "d_bert": 768,
        "ell_bert": 6, "a": 64,
        "K": "trigger keyword vocabulary size",
    },
    "param_counts": param_counts,
    "wall_clock_minutes": {
        "_source": "experiments/archive/training_log.json; paper Sec 4.1",
        "Rules-only": "no training",
        "ABMIL": "~15",
        "Sparse ABMIL (ours)": "~20",
        "AI2TALE-faithful": "~180",
        "Snorkel": "~30 (label model <1 min plus CNN classifier)",
        "BERT-ABMIL": "~154",
        "Sparse BERT (ours)": "~154",
    },
    "big_O_per_email": {
        "rules_only": "O(S L |K|) string matching",
        "cnn_family": ("O(S L d D_cnn) CNN encoding (kernel 3) + "
                       "O(S D_cnn a) attention/MIL head"),
        "bert_family": ("O(S L' d_bert^2 ell_bert) frozen DistilBERT "
                        "encoding + O(S d_bert a) trainable head"),
    },
    "inference_note": ("paper Sec 5: BERT pipeline 7x inference cost vs the "
                       "CNN recipe (frozen claim, unchanged)"),
    "replication_pipeline_note": ("cached 768-d embeddings, ~80 s/run; a "
                                  "different, non-comparable pipeline "
                                  "(paper footnote 3)"),
}

out = os.path.join(project_root, "experiments",
                   "complexity_table_data.json")
with open(out, "w") as f:
    json.dump(data, f, indent=2)
for name, c in param_counts.items():
    print(f"{name:24s} total={c['total']/1e6:8.4f}M "
          f"trainable={c['trainable']/1e3:9.1f}K epoch={c['checkpoint_epoch']}")
print(f"wrote {out}")
