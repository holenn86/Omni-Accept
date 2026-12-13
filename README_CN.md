<div align="center">

# P-Accept v3.0

### 在苦等 6 个月审稿结果之前，先看清你的 AI 论文真实站位。

**面向顶级 AI 会议（`ICLR`、`NeurIPS`、`ICML`、`CVPR`、`ACL`）的严格盲审录用概率与定位评估工具——且在原理与工程上通用支持任意同行评审会议或期刊（如 `ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`OSDI`、`SOSP`、`CHI`、`CCS` 或任意自定义会议）。**

[English](README.md) · [简体中文](README_CN.md) · [**技术报告 (PDF)**](docs/P_Accept_Technical_Report.pdf) · [**中文评审报告示例 (PDF)**](examples/example_report_ICLR2025_Oral_zh.pdf)

[![Version](https://img.shields.io/badge/版本-v3.0-0f172a.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Technical Report](https://img.shields.io/badge/技术报告-v3.0%20PDF-dc2626.svg)](docs/P_Accept_Technical_Report.pdf)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#1-直接通过你的-ai-agent-使用推荐)

</div>

---

![P-Accept 核心实测效果一览](figures/hero_summary_zh.png)

> *完整算法设计、三验证器 Oracle 理论分析、v3.0 第二阶段最佳论文饱和高分区评估、数学校准推导、消融实验及多款前沿大模型（`GPT-6.2-Sol`、`GPT-6.2-Astra`、`GPT-6.3-Astra`、`Gemini 4 Neon`）评测细节，请参阅 **[P-Accept v3.0 技术报告 (PDF)](docs/P_Accept_Technical_Report.pdf)**。*

---

## 核心原理与全流程：为什么能支持任意会议？

直接让大模型孤立地“给论文打 1–10 分”会严重失真：不同模型的严苛程度相差 **2 分以上**，告诉模型“这是我的论文”会触发讨好或反向扣分，且原始打分完全脱离真实会议的录用门槛。

**P-Accept 将审稿重构为“严格盲审的同行锚定对比”：** 把你的手稿与目标会议前一年真实录用的约 10 篇论文匿名混在一起对比排名，不同模型的全局打分偏置自动抵消；再结合目标会议的历史录用率 $\pi_v$ 做贝叶斯先验赔率校准——因此**无需收集闭源会议的拒稿论文，即可零微调迁移至几乎任意学术会议或期刊**。

![P-Accept 全自动盲审工作流](figures/workflow_overview_zh.png)

- **内置顶会预设论文目录（预设优先同领域检索）：** 内置轻量级纯元数据**顶会录用论文预设目录**（`data/presets/`，覆盖 **33 届顶会 / 52,739 篇经核验的主会录用论文**：`ICLR`、`NeurIPS`、`ICML`、`COLM`、`AAAI`、`CVPR`、`ICCV`、`ECCV`、`ACL`、`EMNLP`、`KDD`、`ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`DAC`、`OSDI`、`SOSP`、`SIGMOD`、`CHI`、`CCS`）。只需指定目标会议与年份，P-Accept 会**优先在本地预设目录中通过 TF-IDF 毫秒级匹配同细分领域论文**（自动排除自匹配并保持 Poster/Spotlight/Oral 比例均衡），直接拉取对应开放获取 PDF（对 IEEE/ACM 及受限链接自动执行精确标题 arXiv 检索，仅对目录外会议回退到 OpenAlex），随后锁定进入严格离线盲审。若付费会议开放 PDF 不足 10 篇，则直接输出预设目录中最相近的论文标题与 DOI 供 `--refs-dir` 手动补充，绝不拿无关论文凑数。
- **零泄漏盲审与自动篇幅对齐：** 将草稿与参考论文随机洗牌为完全一致的匿名槽位（`Paper_01..Paper_N`、`doc_01..doc_N/page_m*.jpg`），并自动按目标会议的参考论文篇幅对齐文本与脱敏图页上限（避免 13 页长稿在 6 页制 DAC/ASP-DAC 会议上获得篇幅红利）。
- **KV 缓存独立分维评审、双向换位对抗与持久化缓存：** 默认采用 **单次读入→KV 缓存分叉（Read-Then-Fork）** 独立评估 6 个维度（杜绝模型跨维度“端水平衡”且复用前缀缓存），阶段 C 并行执行 **双向 `A/B + B/A` 换位正反辩护裁决**（彻底消除顺序偏置），并通过内容哈希持久化缓存参考论文档案（`~/.cache/p-accept/eval_cache.jsonl`），修改草稿后复测仅需 ~60–90 秒。
- **高分论文自动触发第二阶段（最佳论文 + Oral / 提名论文并行对比）：** 当第一阶段达到 **Accept（建议录用）** 或 **Strong Accept（强烈推荐）** 时，P-Accept 会提示该论文具有较高录用机会，并自动复用相同的并行盲审流程，额外对比 **10 篇独立的顶档录用论文（AI 顶会包含 3 篇官方最佳/杰出/提名奖论文 + 7 篇同领域 Oral/Spotlight；无 Oral 档位的体系结构/系统顶会如 `ISCA`、`MICRO`、`ASPLOS`、`HPCA` 则优先汇总本会及最相近姊妹顶会的官方最佳论文与 Best Paper Nominee 凑足 10 篇）**，并施加更强的跨年高分门槛惩罚，给出论文在录用论文中的**录用论文内得分（Accepted Score）**——且**绝不修改第一阶段的录用概率**（可用 `--oral-awards` 调整最佳论文数量、`--no-oral` 跳过，或用 `--oral-refs-dir` 指定本地文件夹）。
- **代码级反偷工减料协议锁（Protocol Guard）：** 从底层代码严格强制执行标准评测流程（至少 `K >= 10` 篇去重有效的同领域参考论文、`M >= 3` 轮置换、视觉审计、独立分维与双向换位对抗全开）——AI Agent 未经用户明确许可（`--allow-nonstandard-protocol`）无法擅自缩减参考论文数量或跳过任何环节，且每份 PDF/Markdown/JSON 报告首页均带有防篡改的**协议合规回执（Protocol Compliance Receipt）**。
- **支持任意会议或期刊：** 内置 **18 个主流顶会配置**（`configs/venues.yaml`：`ICLR`、`NeurIPS`、`ICML`、`CVPR`、`ACL`、`ISCA`、`ASPLOS`、`MICRO`、`HPCA`、`DAC`、`ASP-DAC`、`DATE`、`ICCAD`、`OSDI`、`SOSP`、`SIGMOD`、`CHI`、`CCS`）和 **13 本传感相关期刊**（`Nature`、`NC`、`CP`、`PRL`、`PRApplied`、`CE`、`QST`、`PRQuantum`、`Optica`、`TMTT`、`TIM`、`JSEN`、`SNA`），并支持通过 `--accept-rate` 一键评估任意自定义会议或期刊，内置跨年新近度漂移修正与致命伤档位拦截。
  - 例如 `--venue CP` 对应 Communications Physics。程序按期刊全名检索 OpenAlex，也可通过 `--refs-dir` 指定本地参考论文。期刊配置不含预置论文库。
  - 正刊使用 `--venue Nature`，子刊 Nature Communications 使用 `--venue NC`。正刊检索按 OpenAlex 来源 S137773608 和年份核对，可设置 `OPENALEX_API_KEY`。离线时用 `--refs-dir` 指向至少 10 篇去重、同领域、上一年度的正刊论文。
  - [Nature](https://www.nature.com/nature/for-authors/editorial-criteria-and-processes)（整体约 8%，非逐年统计）、QST（25%）、TMTT（26.1%）和 JSEN（25%）采用期刊公布的录用率，来源见 `configs/venues.yaml`。其余 9 本沿用通用假设值 0.25，可用 `--accept-rate` 覆盖。预测结果取决于先验假设。

---

## Agent 直接输出的出版级两段式 PDF 评审报告（支持中英文）

只需让你的 AI Agent 对论文 PDF 运行盲审，P-Accept 会自动生成一份排版清爽、适合直接阅读与分享的**两段式 PDF 评审报告**（**第一部分：评审概览卡**——并排呈现**综合定位 S 型曲线**（横轴论文质量、纵轴录用概率，直观展示“录用线以下 → 边缘竞争区 → 第二阶段饱和高分区”的整体站位，对比 **3 篇最佳/获奖 + 7 篇 Oral/Spotlight** 并内置跨年先验惩罚）与**六边形多维同行画像**；**第二部分：详细评审意见**，支持 `--lang zh` 中文版与 `--lang en` 英文版，同时保存 `.md` 与 `.json`）：

![P-Accept 中文两段式 PDF 评审报告预览](figures/report_pdf_preview_zh.png)

| 定位档位 | 投稿含义 |
| :--- | :--- |
| **Strong Accept（强烈推荐）** | 显著领先往年录用论文**且第二阶段录用论文内得分 > 50%**，具备 Oral / Spotlight / Best Paper 竞争力 |
| **Accept（建议录用）** | 稳健高于目标会议往年平均录用门槛*（若第一阶段达到强烈推荐线但第二阶段得分 ≤ 50%，亦归入此档）* |
| **Borderline Accept（边缘录用）** | 处于录用分数线附近，审稿人匹配与 Rebuttal 影响较大 |
| **Borderline Reject（边缘拒稿）** | 略低于往年录用中位数，建议按诊断意见补强后再投 |
| **Reject（拒稿风险高）** | 与往年录用水平差距明显，建议进行较大规模重做 |

*查看真实生成的 v3.0 完整 PDF 与 Markdown 示例报告：**[ICLR 2025 Oral 中文 PDF（`Kinetix` — 强烈推荐，91.3% · 第二阶段得分 70%）](examples/example_report_ICLR2025_Oral_zh.pdf)** · **[英文 PDF](examples/example_report_ICLR2025_Oral.pdf)**（[MD](examples/example_report_ICLR2025_Oral.md)） · **[NeurIPS 2026 最佳论文（`Scale-Sensitive Shattering` — 强烈推荐，95.5% · 第二阶段得分 96% PDF）](examples/example_report_Scale_Sensitive_Shattering_ICLR2027.pdf)**（[MD](examples/example_report_Scale_Sensitive_Shattering_ICLR2027.md)） · **[大语言模型（`Context Language Models / CLM`，ICLR 2027 — 强烈推荐，86.9% · 第二阶段得分 56% PDF）](examples/example_report_CLM_ICLR2027.pdf)**（[MD](examples/example_report_CLM_ICLR2027.md)） · **[跨学科体系结构（`RPU` vs. ISCA — 边缘拒稿，17.7% PDF）](examples/example_report_RPU_vs_ISCA2025.pdf)**（[MD](examples/example_report_RPU_vs_ISCA2025.md)）。*

---

## 30 秒快速上手

```bash
git clone https://github.com/mikutyan4/P-Accept.git && cd P-Accept
uv venv && uv pip install -e ".[dev]"
# 或使用标准 pip: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

### 1. 直接通过你的 AI Agent 使用（推荐）

一行命令将 P-Accept 安装为 Codex / Claude Code / Gemini / Antigravity / Cursor 的原生 **Agent Skill**，之后直接对话即可完成盲审并输出 PDF 报告：

```bash
p-accept install-skill --agent all
# 或直接运行脚本: ./scripts/install_skill.sh all
```

| AI 助手 | 直接这样说 |
| :--- | :--- |
| **Codex CLI** | *“用 P-Accept 帮我盲审评估这篇论文投 ICLR 2027 的录用概率。”* |
| **Claude Code** | *“用 P-Accept 对 `draft.pdf` 跑一次 NeurIPS 2026 盲审对比。”* |
| **Gemini CLI / Antigravity** | *“用 P-Accept 评估 `paper.pdf` 投 ICML 2026 的定位，并给出最优先的修改项。”* |
| **Cursor** | *“按照 P-Accept 流程评估我的 CVPR 2026 手稿。”* |

### 2. 一行全自动 CLI 或交互式向导

```bash
# 交互式引导向导（无需记忆参数）
p-accept wizard

# 查看全部 33 届内置顶会预设目录（52,739 篇录用论文），或预先检索同领域参考论文：
p-accept presets
p-accept search-peers --candidate ./my_draft.pdf --venue ICLR --year 2027 --top 15

# 一行命令全自动评估（优先从预设目录匹配并下载 10 篇同领域前一年录用论文，离线盲审并自动输出中文 .pdf + .md + .json）：
p-accept evaluate --candidate ./my_draft.pdf --venue ICLR --year 2027 --lang zh --out ./p_accept_report.pdf

# 任意其他会议或自定义会议（只需传入历史录用率 --accept-rate）：
p-accept evaluate --candidate ./my_draft.pdf --venue CHI --year 2026 --accept-rate 0.25 --lang zh --out ./report.pdf

# 可选：对付费闭源会议指定本地参考 PDF 目录，或开启双模型集成：
p-accept evaluate --candidate ./my_draft.pdf --refs-dir ./refs_ISCA_2025 --venue ISCA --year 2026 \
  --model codex:gpt-6.2-sol --ensemble-model codex:gpt-6.2-astra --lang zh --out ./report.pdf

# 随时将任意已有 JSON 报告重新渲染为中文或英文 PDF：
p-accept render-pdf ./report.json --lang zh --out ./report_zh.pdf
```

**推荐评估模型：** **GPT 6.3 Astra**、**GPT 6.2 Sol**、**Gemini 4 Neon**、**Gemini 4 Carbon**、**Opus 5.5**、**Fable 5.2**。

*支持严格离线后端：`codex:*`、`openai:*`、`gemini:*`、`claude:*`、`deepseek:*` 与 `ollama:*`。*

---

## 技术文档与开源协议

| 文档 | 说明 |
| :--- | :--- |
| **[技术报告 (PDF)](docs/P_Accept_Technical_Report.pdf)** | 完整 16 页技术报告：三验证器 Oracle 分析、方法推导、盲审架构、消融与三模型实验 |
| [`RESULTS.md`](RESULTS.md) | 全部实验数据表格与 95% 置信区间 |
| [`main_idea.md`](main_idea.md) | 项目核心动机与面向 AI 自主科研验证的愿景 |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | 公开 OpenReview 与会议论文集重建指南 |

代码基于 **MIT 协议**开源（[`LICENSE`](LICENSE)）。本仓库绝不分发任何受版权保护的论文全文。
