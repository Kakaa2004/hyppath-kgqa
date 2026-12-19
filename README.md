# HybPath-KGQA

**语义引导的启发式—进化混合搜索：面向知识图谱多跳问答的可验证推理**

《人工智能》期末课程论文项目 · 华南农业大学 · 张嘉鹏 · 202425310225

> 大模型负责**提出假设**，图谱负责**裁决事实**，统计校准负责**决定何时回答**。

HybPath 把多跳知识图谱问答写成一个在关系动作序列上的受限搜索问题：Qwen2.5-3B-Instruct 给出少量路径提案，BGE 给出带深度校准的路径语义势能，语义启发式 MCTS 与知识引导遗传算法共享同一路径评估器，所有答案必须由知识图谱执行得到；最后用开发集训练的小样本模型重排候选答案簇，并输出校准后的置信度与“回答／建议拒答”决定。

---

## 1. 成果速览

| 项目 | 文件 |
|---|---|
| 课程论文（PDF，22 页） | [`paper/HybPath_KGQA_课程论文.pdf`](paper/HybPath_KGQA_课程论文.pdf) |
| 课程论文（Word 可编辑） | [`paper/HybPath_KGQA_课程论文.docx`](paper/HybPath_KGQA_课程论文.docx) |
| 课程论文（Word 97–2003） | [`paper/HybPath_KGQA_课程论文.doc`](paper/HybPath_KGQA_课程论文.doc) |
| 运行演示（52.6 秒，带中文旁白与字幕） | [`artifacts/video/HybPath_DEMO.mp4`](artifacts/video/HybPath_DEMO.mp4) |
| 方法总览 | [`artifacts/figures/fig1_architecture.png`](artifacts/figures/fig1_architecture.png) |
| 完整数值结果 | [`artifacts/reports/final_results.json`](artifacts/reports/final_results.json) |

按课程要求命名的提交副本（学号_姓名_论文名，`.pdf` / `.doc` / `.docx`）及同名演示视频位于 [`submission/`](submission/)。

![HybPath 前端：证据化答案界面](artifacts/screenshots/ui_1.png)

演示视频展示的是**真实前端 + 真实后端 + 离线证据回放**：后端读取 held-out 测试题上的完整推理轨迹，逐题展示证据路径、候选重排、原始 LLM 提案和拒答状态。视频包含 1-hop、2-hop、3-hop 成功案例与一个低置信度拒答案例。它不冒称实时 GPU 推理；在线推理脚本见第 5 节。

---

## 2. 核心结果（独立留出测试集）

数据为 MetaQA vanilla；每次均从官方 `dev` 分层抽取 270 题做校准（每跳 90），从官方 `test` 分层抽取 360 题做最终测试（每跳 120）。校准集用于选深度惩罚、重排器正则强度与拒答阈值；测试集仅做最终评估。

| 方法（均用同一批 Qwen 提案与 BGE 分数） | EM ↑ | 集合 F1 ↑ | 1-hop EM | 2-hop EM | 3-hop EM |
|---|---:|---:|---:|---:|---:|
| Dense-BGE top-1 | 47.78 | 55.44 | 52.50 | 68.33 | 22.50 |
| 仅 Qwen2.5-3B 路径规划 | 24.17 | 26.65 | 46.67 | 25.00 | 0.83 |
| MCTS-BGE | 45.00 | 52.29 | 50.00 | 58.33 | 26.67 |
| GA-BGE | 40.83 | 47.44 | 54.17 | 55.83 | 12.50 |
| 混合 · 去 LLM | 43.89 | 51.41 | 52.50 | 52.50 | 26.67 |
| 混合 · 去 GA | 57.50 | 67.28 | 65.00 | 70.83 | 36.67 |
| 混合 · 去 MCTS | 54.72 | 63.65 | 68.33 | 69.17 | 26.67 |
| 混合 · 基座评分器 | 57.50 | 67.34 | 67.50 | 69.17 | 35.83 |
| **HybPath 完整方法：逐跳重排 + 置信度校准** | **69.44** | **79.46** | **91.67** | **80.83** | **35.83** |

数值为百分数。最终方法 EM 的 95% 分层 bootstrap 置信区间为 **[65.28, 73.33]**，F1 为 **[75.77, 82.97]**。

**可靠性：**校准后 ECE 从基座 softmax 的 **35.87% 降到 5.37%**，Brier 从 0.344 降到 0.136，NLL 从 0.963 降到 0.410。在开发集交叉拟合选定阈值 τ=0.7018 下，覆盖率为 **57.78%（208/360）**，覆盖内正确率 **90.38%**，选择性风险 **9.62%**；整体 R-AUROC 为 0.868。目标是回答更有把握的题，而不是对每题都强行作答。

**必须一起阅读的限制：**

- 相对 BGE top-1，EM 提升 **+21.67 个百分点**；相对未经重排的完整基座（57.50），学习式重排与置信度层带来 **+11.94 个百分点**（精确双侧 McNemar p = 6.03×10⁻⁸）。
- 在完整基座中，去掉 GA 的 EM 同样为 57.50%；重排后完整方法仅比“去 GA”高 **0.56 个百分点**（p=0.625，不显著）。**不能声称 GA 单独带来显著增益**；MCTS 的增量也较小（基座 +2.78pp，p=0.031；重排后 +3.06pp，p=0.0074），LLM 软先验的贡献更稳定，但单独使用 LLM 很弱。
- 候选池的顶层正确率与最终正确率仍有距离：前 32 候选簇中 gold 答案集在池率为 84.44%，最终 EM 为 69.44%。3-hop 成功率只有 **35.83%**，且置信度分组仍不够理想；高置信度错误有 20 题，正确但被拒答有 62 题。
- 本研究不是 MetaQA 全量排行榜结果，不声称 SOTA；只报告固定种子、单次冻结配置、缩放训练成本后的课程研究结论。

完整分析（风险-覆盖曲线、逐跳可靠性、配对检验、事后消融诊断）见论文第 4 节与 [`artifacts/reports/final_results.json`](artifacts/reports/final_results.json)。

---

## 3. 方法一览

![HybPath-KGQA 方法总览](artifacts/figures/fig1_architecture.png)

1. **可验证动作空间**：9 个关系 × 正反方向 = 18 个带方向动作；深度 1–3 的全部路径数为 18 + 324 + 5,832 = **6,174**。正动作沿头到尾，负动作沿尾到头。
2. **语义先验**：对每条路径递归生成英文自然语言模板，问题与模板用 BGE-small-en-v1.5 编码后取余弦相似度；用开发集选出深度惩罚 λ=0.02，得 `s_λ(π)=cos(π,q)−0.02|π|`，避免越长越相似的偏置。
3. **Qwen 路径提案**：Qwen2.5-3B-Instruct 用 4 条合成 few-shot、贪心解码、受限输出格式（最多 4 条、每条 ≤3 步）提出关系路径；不提供测试答案，也不把实体生成当作答案。无效动作、方向错误与超深计划会被拒绝或降级为软特征。加入实体邻接“图剖面”的长提示反而更差，已作为负结果记录。
4. **语义 MCTS**：势能 `V(u)=max_{π extends u}s_λ(π)`，在 6,174 条模板上一次性算好；先验 `softmax(V(u·a)/τ+α·c(u·a))`，τ=0.05、α=0.35；之后按 `Q+c√(ln N)/(1+N_child)` 选择子节点（c=1.25）。每模拟扩展一个节点，共 120 次，奖励为可执行路径的 `max(0,g)`，不可执行/死端为 0。
5. **知识引导 GA**：36 个个体、16 代、精英保留 4、3 元锦标赛；初始种子来自 LLM/MCTS、BGE top 模板与随机语义偏置序列；前缀-后缀交叉、替换/插入/删除变异，保持合法长度 1–3；fitness 为 `g`（不可执行再减 1.5）。
6. **共享路径评估器**：`g(π)=s_λ(π)+0.75·1[π∈Π_Q]+0.20·soft(π,Π_Q)+0.10·1[E(π)≠∅]`。`E(π)` 是对路径逐跳执行得到的精确答案集；答案集相同的路径聚成一簇，簇分 `G(C)=max g(π)+0.025·log(1+(支持路径数−1))`。预测最终只来自图谱中的真实实体，不由 LLM 自由生成。
7. **小样本逐跳候选重排**：对基座 top-32 答案簇提取 17 个特征（基座分/间隔、语义、深度、LLM 一致性、答案结构），按 1/2/3-hop 分别训练标准化 L2 逻辑回归（HopwiseReranker，λ=10）；270 题分 5 折（按 hop 分层）用于选择 λ 和交叉拟合概率。在全部 270 题上重训后冻结。
8. **置信度校准与选择性回答**：用开发集交叉拟合的 17 维特征逻辑回归输出“当前答案集完全正确”的概率；在目标选择性风险 10% 下由 dev 选阈值 τ=0.7018049。测试时概率低于阈值则显示 TOP CANDIDATE · NOT ENDORSED，建议人工复核或拒答。

> 计算边界说明：深度 ≤3 的动作串只有 6,174 条。BGE 对所有模板仅编码一次；MCTS/GA 的评估器局部可执行性缓存使显式搜索在这个小空间上非常快。核心实验不是“必须用搜索才能找到”，而是研究**在固定调用/评估预算下，语义先验、LLM 提议、启发式与进化搜索如何互补，以及如何把路径分数变成可信的答案概率**。即使在 6,174 条模板上枚举分数求势能，也不将穷举结果作为最终预测。

---

## 4. 不装 GPU 也能运行：离线证据回放

演示服务只依赖 Python 标准库。先克隆仓库并进入根目录：

```bash
python web/server.py --port 8765
# 浏览器打开 http://127.0.0.1:8765
```

左侧可切换 4 道留出集问题：单跳演员查询、两跳编剧→演员、三跳导演的导演→影片语言、以及一个模型低置信而拒答的样本。后端 `GET /api/health`、`GET /api/examples`、`POST /api/query`；仅接受缓存中存在的 qid/问题，不会假装任意问题都能在线推理。

再次生成离线缓存（不需要 GPU）：

```bash
python scripts/build_demo_cache.py
# -> artifacts/demo/demo_cache.json
```

截图来自 Microsoft Edge 实际渲染：`artifacts/screenshots/ui_1.png` … `ui_4.png`；视频为同一 UI 的自动交互录制。

---

## 5. 从模型到论文结果：完整复现

### 5.1 环境与模型

- 实测环境：Linux，Python 3.12，PyTorch 2.8（CUDA），NVIDIA RTX 3090 24GB，`transformers==4.51.3`、`accelerate==1.6.0`。
- 依赖：`pip install -r requirements.txt`（仅核心实验）；论文图表/录制另见 `requirements-analysis.txt`。
- 需要两个本地权重目录：`Qwen2.5-3B-Instruct` 与 `bge-small-en-v1.5`。仓库**不**分发模型权重。可从 Hugging Face 获取 `Qwen/Qwen2.5-3B-Instruct`、`BAAI/bge-small-en-v1.5`；网络受限时可设 `HF_ENDPOINT` 指向可用镜像后用 `huggingface-cli download`。
- 下文记 `MODELS=/path/to/models`，任务在仓库根目录执行；Windows 可用对应路径替换。
- 随仓库已附带：原始 MetaQA 七文件（`data/metaqa/`）、固定划分 manifest（`data/processed/manifest.json`）、BGE 问题×模板分数（`artifacts/semantic/semantic_scores.npz`）、Qwen 提案（`artifacts/plans/qwen_plans.jsonl`）、开发集拟合的模型与最终测试轨迹。所以**只复算论文结果不需要 GPU，也不需要重新下载模型**。

### 5.2 数据划分

```bash
python scripts/make_manifest.py --calibration-per-hop 90 --output data/processed/manifest.json
```

固定种子 20261219，无放回分层随机：calibration 270（dev 90/hop）、pilot 18（dev 6/hop，仅早期 prompt 试跑）、test 360（官方 test 120/hop）。最终测试 qid 固定在 manifest 中；`pilot` 不进入最终统计。数据统计：133,582 三元组、43,234 实体、9 个关系、平均无向度 6.233。

### 5.3 语义先验与 Qwen 规划（GPU）

```bash
python scripts/run_semantic.py --model-dir "$MODELS/bge-small-en-v1.5" \
  --out-dir artifacts/semantic --device cuda

python scripts/run_llm_plans.py --model-dir "$MODELS/Qwen2.5-3B-Instruct" \
  --out artifacts/plans/qwen_plans.jsonl --splits calibration pilot test \
  --batch-size 6 --max-new-tokens 160 --prompt-version legacy_v1 --resume
```

实测约 1 分钟模板编码、2–3 分钟 648 题 greedy 规划（RTX 3090）。数据/输出均为 UTF-8；使用 GPU 需要较新 CUDA；CPU 运行极慢且非实测路径，不推荐。

### 5.4 基座方法、消融与校准（CPU 可复算）

```bash
# 8 个基座/消融方法，共用同一组 Qwen 提案和 BGE 分数
python scripts/run_experiments.py --split calibration --out-dir artifacts/runs/final \
  --tag _base_semrepro
python scripts/run_experiments.py --split test --out-dir artifacts/runs/final \
  --tag _base_semrepro

# 在 calibration 上保存 hyb_full + top-32 候选簇，以拟合重排器；只使用 calibration
python scripts/run_experiments.py --split calibration --methods hyb_full \
  --out-dir artifacts/runs/final --tag _calpool --rerank-pool 32 \
  --keep-candidate-pool --resume
# 仓库已经把这一产物放在 final/calibration_hyb_full_calpool.jsonl

python scripts/fit_calibrators.py \
  --traces artifacts/runs/final/calibration_hyb_full_calpool.jsonl \
  --manifest data/processed/manifest.json --out-dir artifacts/calibration_hopwise \
  --folds 5 --seed 20261219 --l2-grid 0.1 0.3 1 3 10 30 100 \
  --reliability-l2 1.0 --target-selective-risk 0.10

# 最终冻结配置：dev 拟合好的重排器，仅在 test 评估
python scripts/run_experiments.py --split test --methods hyb_full \
  --out-dir artifacts/runs/final --tag _calibrated --rerank-pool 32 \
  --reranker artifacts/calibration_hopwise/candidate_reranker.json
```

如果从零跑，`calibration_hyb_full_calpool.jsonl` 的生成命令与上面一致；仓库保留它是因为 `fit_calibrators.py` 需要每个候选簇的完整特征。标为 `_calibrated_ablation` 的测试文件和论文中的“事后重排诊断”是**探索性**地把同一个 dev 拟合重排器应用到其他候选池，不用于声称主比较或调参；主结果是 `test_hyb_full_calibrated.jsonl`。

### 5.5 汇总、图表、论文

```bash
python scripts/analyze_results.py
python scripts/make_figures.py     # 需要 matplotlib；重写 artifacts/figures
python scripts/build_demo_cache.py
```

论文源码生成器为 [`paper/build_manuscript.py`](paper/build_manuscript.py)，只依赖 `python-docx`（Python 3.10+）。已提交最终三格式，无需重新生成；若修改：

```bash
python paper/build_manuscript.py
# 用 Microsoft Word 打开 DOCX，另存为 PDF 与 Word 97–2003 .doc。
# 本仓库的 PDF/DOC 使用 LibreOffice 无界面渲染；可用以下命令得到等价文件：
soffice --headless --convert-to pdf --outdir paper paper/HybPath_KGQA_课程论文.docx
soffice --headless --convert-to 'doc:MS Word 97' --outdir paper paper/HybPath_KGQA_课程论文.docx
```

Windows 若没有 `soffice`，可直接用 Word/WPS 打开 `.docx` 导出；不要改文件名前缀。预览截图为仓库随附产物。

### 5.6 重新录制 52.6 秒演示（可选，Windows）

`scripts/record_demo.py` 用 Playwright 驱动本机 Edge，同步显示已有中文 TTS 旁白并调用 ffmpeg 混流。它需要 `artifacts/video/narration/*.wav`；该临时 TTS 目录未纳入 Git（由 Windows `Microsoft Huihui Desktop` 生成），并不影响随附 MP4。若不重录音频，直接使用最终 MP4 即可。

---

## 6. 仓库结构

```text
hyppath-kgqa/
├─ README.md
├─ LICENSE / requirements*.txt
├─ src/hyppath/              # 可安装式纯 Python 包源码
│  ├─ schema.py kg.py semantic.py      # 动作/模板、图谱执行与缓存、BGE/TemplateBank
│  ├─ scoring.py search.py pipeline.py # 共享评估器、MCTS/GA、8 种方法
│  ├─ rerank.py calibrate.py           # 逐跳重排/逻辑回归、ECE/风险覆盖/选择性指标
│  └─ planner.py                        # 受限 few-shot 提示与宽容但有校验的解析
├─ scripts/                  # 划分、模型编码、规划、实验、拟合、分析、作图、缓存、录制
├─ web/                      # server.py（标准库 HTTP）+ static/{index.html,style.css,app.js}
├─ tests/                    # unittest 单元测试
├─ data/metaqa/              # 原始 MetaQA vanilla（带来源说明）
├─ data/processed/           # manifest.json（seed=20261219）
├─ paper/                    # 中文课程论文：_docx/.doc/.pdf + 可重生成源码
└─ artifacts/
   ├─ calibration_hopwise/   # dev 交叉拟合报告、reranker/reliability JSON、OOF 轨迹
   ├─ semantic/              # BGE 语义分数与 6,174 路径模板
   ├─ plans/                 # Qwen 提案及解析摘要（含失败提示版本的开发记录）
   ├─ runs/final/            # 最终 held-out 每条题 trace、summary、配置；含 calpool
   ├─ reports/final_results.json # 全部论文表/检验/风险数值来源
   ├─ figures/               # 论文图 1–4
   ├─ screenshots/           # UI 回放四态截图
   ├─ demo/demo_cache.json   # 离线回放缓存
   └─ video/HybPath_DEMO.mp4 # 最终 DEMO
```

注意：`artifacts/runs/final/calibration_hyb_full_calpool.jsonl` 已从早期工作目录复制到 final；`scripts/fit_calibrators.py` 的路径以 README 为准。大型临时训练/诊断输出（`.deps`、`runs_diag`、旧 `runs_legacy`、浏览器缓存、旧全局重排尝试）不纳入版本控制。

---

## 7. 可追溯性、测试与复现约定

```bash
python -m unittest discover -s tests -v
```

测试覆盖提示解析、动作空间/路径模板、图谱正反遍历与种子排除、评估器/答案集聚类、确定性搜索和校准基础函数；不依赖 GPU 或模型。正式复算：

```bash
python scripts/analyze_results.py
# 再与已提交的 artifacts/reports/final_results.json 比较
```

- **无测试泄漏**：Qwen 的 few-shot 是合成示例；BGE、MCTS、GA 不用测试金标；深度惩罚、reranker、reliability 与阈值只来自 dev/calibration；最终测试只用冻结配置评估一次。论文中的 `calibration_hyb_full_calibrated.jsonl` 是全 270 题重训后的 in-sample 诊断，不用于报告主测试结果或选择超参。
- **引用证据**：每条 trace 包含预测、gold、路径、步骤、候选簇、特征和逐题 EM/F1；`analyze_results.py` 重新计算 EM/F1、分层 bootstrap CI、精确 McNemar、风险覆盖和校准指标。
- **数据与许可**：原始 MetaQA 数据来自公开基准（见 [`data/metaqa/README.md`](data/metaqa/README.md)），其版权归原作者；本项目新增代码与论文文本为课程项目作品，代码以 MIT 许可发布。Qwen 与 BGE 权重不随仓库分发，请遵守各自许可。
- **生成式 AI 使用**：本项目在代码、实验、论文写作与演示制作中使用 AI 编程/写作辅助；所有实验数字均来自可重跑的实际输出，文献信息按论文参考文献核对，不把模型生成内容当作证据。

更详细的作者、学校封面信息、算法公式、逐题错误案例、统计检验、复现成本与系统截图均见论文。若仅想快速查看结果，请先读论文第 4 节与 `final_results.json`。
