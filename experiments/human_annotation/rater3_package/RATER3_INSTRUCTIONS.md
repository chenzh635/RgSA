# Third Independent Rater — Phishing Sentence Annotation (pilot_30)

## 背景与目的 / Background and purpose

本批次是一项学术论文修订要求的**独立第三方人工验证**：同一批 30 封钓鱼邮件（213 个句子）此前已由两位标注者独立标注，现在需要第三位标注者在**完全盲化**的条件下重标，用于计算三人一致性（Fleiss κ、两两 Cohen κ）与多数表决基准。

This batch is an **independent third-party human validation** requested in a
journal revision. The same 30 phishing emails (213 sentences) were previously
annotated independently by two raters. You are asked to re-annotate them
**fully blind**, enabling three-rater agreement (Fleiss' κ, pairwise Cohen's
κ) and majority-vote benchmarks.

## 独立性要求（硬性） / Independence requirements (mandatory)

1. 标注期间不得与任何其他标注者讨论邮件内容或标签；不要查看他人的标注结果。
   Do not discuss the emails or labels with anyone, and do not inspect any
   other rater's annotations.
2. 仅依据邮件文本判断。工具与数据文件不含模型注意力分、规则分、模型预测或历史标签；
   不要查阅任何模型输出。
   Judge from the email text alone. The tool and data file contain no model
   outputs, rule scores, predictions, or prior labels; do not seek any.
3. 如发现自己无意中看到了相关结果，立即停止并告知项目负责人，该邮件批次作废重来。
   If you realize you have seen such results, stop and tell the project lead;
   the batch would be restarted.

## 操作步骤 / Steps

1. 双击用浏览器打开 `annotate.html`（无需联网、无需安装任何软件）。
   Open `annotate.html` in a browser (offline; nothing to install).
2. 填写你的名字（英文/拼音，用于导出文件名），阅读第一屏背景导读后点「我已了解」。
   Enter your name (English or pinyin), read the intro screen, and confirm.
3. 点「加载数据」选择本文件夹中的 `pilot_30.json`。
   Load `pilot_30.json` from this folder.
4. 逐封逐句标注 **Y / N / ?**（快捷键 `Y`/`N`/`?`，`↑↓` 选句，`←→` 换邮件）。
   标注规则完全遵循同目录 `ANNOTATION_PROTOCOL.md`（v2）：看意图不看关键词；
   签名/页脚一律 N；标 `?` 必须写一句理由；有的邮件可能全 N。
   Label every sentence **Y / N / ?** following `ANNOTATION_PROTOCOL.md` (v2)
   in this folder: judge intent rather than keywords; signatures/footers are
   always N; `?` requires a short reason; some emails may have no Y at all.
5. 全部 30 封完成后，点「导出 CSV」**和**「导出 JSON」，两个文件都发给项目负责人。
   文件名保持工具默认格式 `annotations_<你的名字>_pilot_30_<时间>.csv/.json`。
   After all 30 emails are done, export **both** CSV and JSON and return both
   files to the project lead, keeping the default filenames.
6. 进度自动保存在本机浏览器；换电脑前先导出。建议一次性完成，预计 30–45 分钟。
   Progress is saved locally in the browser; export before switching machines.
   One sitting is recommended; expected time 30–45 minutes.

## 时间 / Timeline

- 请于 **2026-12-12（周六）前** 完成并回传（如有冲突请尽早告知项目负责人）。
  Please complete and return by **2026-12-12 (Saturday)**; tell the project
  lead early if this deadline is unworkable.

## 文件清单 / Package contents

| 文件 | 说明 |
|---|---|
| `annotate.html` | 离线盲标工具 |
| `pilot_30.json` | 30 封邮件、213 句（中英对照，译文仅供理解） |
| `ANNOTATION_PROTOCOL.md` | 完整标注规则 v2（Y/N/? 定义、仲裁与边界约定） |
| 本文件 | 第三方验证专项说明 |
