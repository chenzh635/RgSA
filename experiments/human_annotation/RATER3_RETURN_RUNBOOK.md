# R1 第三标注者回收处理 Runbook（2026-12-07 预置）

触发条件：rater3 交回 `annotations_<name>_pilot_30_<时间戳>.csv`（和/或 .json）。
硬规则：**所有数字只能来自本 runbook 的实跑输出，禁止手填、禁止重跑到"满意"为止**；
GT 一次性终评约束在此同样适用——第三标注是 R1 审稿响应，不用于任何模型/超参选择。
预计总工时：30–45 分钟（纯 CPU，无需 MPS）。

## 0. 收件核验（先做，不过则邮件退回补标）

1. 把交回文件放入 `experiments/human_annotation/rater3_returns/`（新建目录，勿动 rater3_package/）。
2. 行数：CSV 数据行必须 = 213（30 封邮件），email_id 集合与
   `rater3_package/pilot_30.json` 完全一致；标签取值仅 Y/N/?，? 行须有 reason。
3. 盲化核验：交回文件中不得出现 stratum/spearman/misclassified/pred_prob/
   model_attention/rule_score 等字段（grep 计数须为 0，"attention" 仅允许出现在邮件正文原词里）。
4. 记录交回时间（deadline 2026-12-12）与文件 SHA-256，写入本目录 `intake_log.md`。

## 1. 统一为三个 CSV

rater3 的 CSV 列已是脚本所需格式
（email_id,sentence_idx,sentence_text,is_phishing_sentence,reason，无 stratum 列，脚本容错）。
chan/li 现存只有 JSON 导出，用 stdlib 一次性转换（生成物放 rater3_returns/，不改历史原件）：

```bash
cd "$(git rev-parse --show-toplevel)"   # 仓库根目录（含 experiments/）
python3 - <<'EOF'
import csv, json, pathlib
out = pathlib.Path("experiments/human_annotation/rater3_returns")
out.mkdir(exist_ok=True)
for name, src in [
    ("chan", "experiments/human_annotation/exports/annotations_chan_pilot_30_2026-09-01-15-13.json"),
    ("li",   "experiments/human_annotation/exports/annotations_li_pilot_30_2026-09-06-14-45.json")]:
    d = json.load(open(src))
    with open(out/f"annotations_{name}_pilot30.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["email_id","sentence_idx","sentence_text","is_phishing_sentence","reason"])
        for r in d["annotations"]:
            w.writerow([r["email_id"], r["sentence_idx"], r["sentence_text"], r["label"], r.get("reason","")])
    print("wrote", name, len(d["annotations"]), "rows")
EOF
```

## 2. 三人一致性（Fleiss + 两两 Cohen + 分层）

```bash
python3 src/annotation_agreement.py \
  experiments/human_annotation/rater3_returns/annotations_chan_pilot30.csv \
  experiments/human_annotation/rater3_returns/annotations_li_pilot30.csv \
  experiments/human_annotation/rater3_returns/annotations_<RATER3>_pilot_30_<stamp>.csv \
  --names chan li <RATER3> \
  --out experiments/human_annotation/agreement_pilot_3rater
```

产出 `agreement_report.json`（fleiss_kappa、pairwise 两两 Cohen κ 与混淆矩阵、
label_distribution_ref_rater、by_stratum——rater3 无 stratum 列时分层须另做 step 4 关联）
与 `disagreements.csv`。先跑 `python3 src/annotation_agreement.py --selftest` 确认环境。
对照基线：两人报告在 `agreement_pilot_2rater/agreement_report.json`（Fleiss/Scott π=0.3967，raw 0.756）。

## 3. Majority-vote flip 分析（回复信承诺指标）

脚本的逐人输出含 `majority_or_TIE`，但"加入第三票后两人多数是否翻转"需单独计算。
下列 stdlib 片段读三个 CSV，输出：两人一致/分歧句数、三人多数下的翻转数与 TIE 数。

```bash
python3 - <<'EOF'
import csv, collections, json
base = "experiments/human_annotation/rater3_returns/"
files = {"chan": base+"annotations_chan_pilot30.csv",
         "li":   base+"annotations_li_pilot30.csv",
         "r3":   base+"annotations_<RATER3>_pilot_30_<stamp>.csv"}
lab = {}
for who, path in files.items():
    with open(path, encoding="utf-8-sig") as f:
        lab[who] = {(int(r["email_id"]), int(r["sentence_idx"])): r["is_phishing_sentence"]
                    for r in csv.DictReader(f)}
keys = sorted(set(lab["chan"]) & set(lab["li"]) & set(lab["r3"]))
assert len(keys) == 213, len(keys)
flips, ties2, ties3, agree2 = 0, 0, 0, 0
for k in keys:
    a, b, c = lab["chan"][k], lab["li"][k], lab["r3"][k]
    if a == b:
        agree2 += 1
        if collections.Counter([a, b, c]).most_common(1)[0][0] != a:
            flips += 1          # 原本一致的两人判断被第三票推翻（含 ? 场景，人工复核）
    else:
        ties2 += 1              # 两人分歧 → 第三票直接决定多数
        if len({a, b, c}) == 3:
            ties3 += 1          # Y/N/? 三家各一，三人仍 TIE，须保留 adjudication 规则
res = {"n": 213, "two_rater_agree": agree2, "two_rater_disagree": ties2,
       "majority_flips_on_agreed_items": flips, "three_way_TIE": ties3,
       "flip_fraction": flips/213, "disagreement_fraction": ties2/213}
json.dump(res, open("experiments/human_annotation/agreement_pilot_3rater/majority_flip.json","w"), indent=1)
print(json.dumps(res, indent=1))
EOF
```

## 4. 分层 κ（分析侧关联，绝不外发 stratum 映射）

rater3 包不含 stratum；用 `analyst_only/pilot30_stratum_map.json`（email_id→stratum）
在分析侧 join，按 high/mid/low_spearman、misclassified、supplement 分层重算 κ
（可复用 `agreement_report` 逐人明细 + 该映射，或在本目录新建小脚本；
输出同样写入 agreement_pilot_3rater/）。

## 5. 写入论文（只替换占位符，不得改其他数字/措辞）

**§4.4（paper.tex 现稿 line 233 那段之后追加 2–4 句）模板：**

> A third independent rater re-annotated the same 30 emails blind under the
> same protocol (no model outputs, rule scores, or prior labels in the
> package). Three-rater Fleiss' $\kappa$ is `__FLEISS__`, with pairwise Cohen
> $\kappa$ `__K_CHAN_LI__` / `__K_CHAN_R3__` / `__K_LI_R3__` (raw agreement
> `__RAW3__`). Adding the third vote changes the two-rater majority on
> `__FLIPS__` of 213 sentences (`__FLIP_PCT__`\%); `__TIE3__` items remain
> unresolved and follow the written adjudication rule. The two-rater ceiling
> estimate (`$\kappa=0.398$`) is therefore stable rather than an artifact of
> one rater pair.

**Discussion D5（line 358 替换 "a theory-neutral human re-annotation of
30–50 emails is planned" 整句）：**

> A theory-neutral third-rater re-annotation of the 30-email pilot is now
> complete: three-rater Fleiss' $\kappa$ `__FLEISS__` and a majority-vote flip
> rate of `__FLIP_PCT__`\% bound the human disagreement the benchmark inherits,
> consistent with the calibrated-anchor interpretation above.

**回复信**：`review/response_letter_camera_ready_draft.md` 中
`【PENDING R1 numbers】` 整段替换为真实 Fleiss/Cohen/flip 数字；
删除文首 Status 的 PENDING 说明与全部【】括号（含 no-Holm 内部标记）。

## 6. 定稿动作

1. 英文源改完 → tectonic 非沙箱重编译（配方见记忆 icmlc-15page-closure-recipe），
   PyPDF2 复测**必须仍 ≤15 页**；若 R1 增量撑破，按既定降级路径 scriptsize 7pt，
   不得删数字/披露。
2. 替换 `paper/paper.pdf`；同步 paper_zh.tex（单源联动规则）。
3. 重打源文件 zip 与 SHA-256（见投稿清单 A7）。
4. 更新 r6_claim_audit 登记册 D5 行（pending R1 → closed，附真实数字）。
5. 三人手签 `annotator_identity_statement_draft.md` 仍属独立用户侧事项，勿遗漏。

## 7. 兜底（若 12/12 未回收）

不得编造或用旧数据冒充。回复信 R1 改为：现有两个独立人工触点（双盲试点 κ=0.398、
56 袋人工裁决 14/5/37）+ 带明确时间线的第三标注扩展计划；§4.4/D5 保持现稿不增删，
并在信中说明标注包已发出、回收延迟的客观原因。
