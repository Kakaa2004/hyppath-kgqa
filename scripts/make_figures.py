"""Rebuild the paper figures from the frozen result artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hyppath.calibrate import LogisticCalibrator, feature_vector, risk_coverage_curve  # noqa: E402

OUT = ROOT / "artifacts" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
REPORT = json.loads((ROOT / "artifacts" / "reports" / "final_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.edgecolor": "#70807d",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

TEAL = "#0d625c"
TEAL2 = "#289486"
MINT = "#cfe9e1"
PALE = "#edf5f1"
GOLD = "#c78a32"
PALE_GOLD = "#f3e4c9"
INK = "#1c2c2a"
GREY = "#6f7e7b"
ROSE = "#b14b52"


def rounded(ax, x, y, w, h, fc, ec="none", lw=1.0, r=1.8, alpha=1.0, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={r}", fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, xy1, xy2, color=GREY, lw=1.7, connectionstyle="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw, connectionstyle=connectionstyle, zorder=4))


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(12, 6.7), dpi=230)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 70)
    ax.axis("off")
    ax.text(1.5, 67.5, "HybPath-KGQA", fontsize=16, weight="bold", color=TEAL)
    ax.text(25.5, 67.7, "语义引导的启发式—进化混合搜索  /  方法总览", fontsize=10.5, color=GREY)
    stages = [(1.5, 36.5, "#edf4f0", "01  语义先验与路径提案"), (46.0, 32.5, "#ecf3f7", "02  混合搜索"), (81.5, 37.0, "#f8f1e9", "03  验证、校准与拒答")]
    for x, w, color, title in stages:
        rounded(ax, x, 2.2, w, 62.0, color, r=2.2, z=0)
        ax.text(x + 1.8, 61.8, title, fontsize=11.3, weight="bold", color=INK)
    # --- stage 1
    rounded(ax, 4.0, 48.5, 31.5, 10.0, "white", "#9dbdb4", 1.0)
    ax.text(19.75, 55.2, "问题 q  +  主题实体 e", ha="center", va="center", fontsize=11.0, weight="bold", color=INK)
    ax.text(19.75, 51.1, "e 由问题中的 [方括号] 标注", ha="center", va="center", fontsize=9.0, color=GREY)
    rounded(ax, 4.0, 31.4, 31.5, 13.6, "white", GOLD, 1.4)
    ax.text(19.75, 40.7, "Qwen2.5-3B-Instruct", ha="center", va="center", fontsize=11.2, weight="bold", color=INK)
    ax.text(19.75, 37.0, "受限 few-shot 路径提案", ha="center", va="center", fontsize=9.8, color=INK)
    ax.text(19.75, 33.8, "输出至多 K 条合法动作序列 π", ha="center", va="center", fontsize=9.1, color=GREY)
    arrow(ax, (19.75, 48.3), (19.75, 45.3), color=GOLD)
    rounded(ax, 4.0, 15.2, 31.5, 12.7, "white", TEAL2, 1.4)
    ax.text(19.75, 23.7, "BGE-small-en-v1.5", ha="center", va="center", fontsize=11.2, weight="bold", color=INK)
    ax.text(19.75, 20.5, "问题与 6,174 条关系路径模板编码", ha="center", va="center", fontsize=9.4, color=INK)
    ax.text(19.75, 17.4, "深度校准语义先验  s(π|q) − 0.02·|π|", ha="center", va="center", fontsize=9.1, color=GREY)
    arrow(ax, (4.0, 53.2), (2.7, 53.2), color=TEAL2, lw=1.4)
    ax.plot([2.7, 2.7], [53.2, 21.5], color=TEAL2, lw=1.4, zorder=4)
    arrow(ax, (2.7, 21.5), (3.8, 21.5), color=TEAL2, lw=1.4)
    ax.text(19.75, 9.3, "动作 = 关系 × 方向（+ 头→尾，− 尾→头）\n搜索空间：18 + 324 + 5,832 = 6,174 条路径", ha="center", va="center", fontsize=9.0, color=GREY, linespacing=1.6)
    # --- stage 2
    rounded(ax, 48.0, 40.8, 28.5, 14.7, "white", TEAL, 1.4)
    ax.text(62.25, 51.6, "语义启发式 MCTS", ha="center", va="center", fontsize=11.3, weight="bold", color=INK)
    ax.text(62.25, 47.5, "势能预热 + LLM 计数先验", ha="center", va="center", fontsize=9.6, color=INK)
    ax.text(62.25, 43.9, "PUCT 选择 · 120 次模拟", ha="center", va="center", fontsize=9.2, color=GREY)
    rounded(ax, 48.0, 21.6, 28.5, 13.8, "white", GOLD, 1.4)
    ax.text(62.25, 31.5, "知识引导遗传搜索", ha="center", va="center", fontsize=11.3, weight="bold", color=INK)
    ax.text(62.25, 27.7, "前缀–后缀交叉 · 合法变异 · 锦标赛选择", ha="center", va="center", fontsize=9.3, color=INK)
    ax.text(62.25, 24.3, "种群 36 · 演化 16 代", ha="center", va="center", fontsize=9.2, color=GREY)
    rounded(ax, 48.0, 7.0, 28.5, 10.8, PALE, "#b7cfc8", 1.0)
    ax.text(62.25, 13.7, "共享路径评估器 g(π)", ha="center", va="center", fontsize=10.1, weight="bold", color=INK)
    ax.text(62.25, 9.8, "语义先验 + 规划一致度 + 可执行性 + 答案支持度", ha="center", va="center", fontsize=8.6, color=GREY)
    arrow(ax, (62.25, 40.6), (62.25, 35.8), color=TEAL)
    arrow(ax, (62.25, 21.4), (62.25, 18.0), color=GOLD)
    arrow(ax, (36.4, 41.0), (47.8, 48.0), color=GOLD, lw=1.5)
    arrow(ax, (36.4, 23.0), (47.8, 43.0), color=TEAL2, lw=1.5)
    ax.text(39.3, 47.8, "提案", fontsize=8.4, color=GOLD, rotation=30)
    ax.text(39.0, 31.5, "语义势能", fontsize=8.4, color=TEAL2, rotation=36)
    # --- stage 3
    rounded(ax, 84.0, 45.2, 32.0, 11.3, "white", "#9dbdb4", 1.0)
    ax.text(100.0, 52.2, "KG 执行与答案簇合并", ha="center", va="center", fontsize=10.7, weight="bold", color=INK)
    ax.text(100.0, 48.3, "精确答案集去重 · 支持路径计数", ha="center", va="center", fontsize=8.8, color=GREY)
    rounded(ax, 84.0, 28.3, 32.0, 12.1, "white", TEAL, 1.4)
    ax.text(100.0, 36.1, "逐跳小样本重排器", ha="center", va="center", fontsize=10.8, weight="bold", color=INK)
    ax.text(100.0, 32.1, "17 个候选簇特征 · L2 正则逻辑回归", ha="center", va="center", fontsize=8.8, color=INK)
    ax.text(100.0, 29.6, "dev 5 折选择 λ = 10", ha="center", va="center", fontsize=8.4, color=GREY)
    rounded(ax, 84.0, 12.4, 32.0, 11.0, "white", "#d2a15c", 1.4)
    ax.text(100.0, 19.8, "置信度校准与选择性回答", ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(100.0, 15.7, "校准 ECE · 交叉拟合阈值 τ = 0.7018", ha="center", va="center", fontsize=8.5, color=GREY)
    arrow(ax, (76.8, 13.0), (83.8, 45.2), color=TEAL, lw=1.6,
          connectionstyle="angle3,angleA=0,angleB=90")
    ax.text(80.7, 27.0, "候选\n答案簇", ha="center", va="center", fontsize=7.6, color=TEAL, linespacing=1.2)
    arrow(ax, (100.0, 45.0), (100.0, 40.7), color=TEAL)
    arrow(ax, (100.0, 28.1), (100.0, 23.7), color=GOLD)
    rounded(ax, 84.0, 3.8, 15.1, 5.6, TEAL, r=1.2)
    ax.text(91.55, 6.6, "证据充分 → 返回答案集", ha="center", va="center", fontsize=8.4, color="white", weight="bold")
    rounded(ax, 101.0, 3.8, 15.0, 5.6, "#f7e2e2", ROSE, 1.0, r=1.2)
    ax.text(108.5, 6.6, "低置信 → 选择性拒答", ha="center", va="center", fontsize=8.4, color=ROSE, weight="bold")
    arrow(ax, (99.0, 12.2), (93.0, 9.6), color=TEAL, lw=1.5)
    arrow(ax, (101.0, 12.2), (108.0, 9.6), color=ROSE, lw=1.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT / "fig1_architecture.png", dpi=230)
    plt.close(fig)


def fig2_overall():
    rows = REPORT["table_rows"][:-1]
    names = ["稠密检索 BGE top-1", "仅 Qwen 规划", "MCTS-BGE", "GA-BGE", "混合 · 去 LLM", "混合 · 去 GA", "混合 · 去 MCTS", "混合基座评分器", "HybPath 完整方法（本文）"]
    em = np.array([r["em"] for r in rows]) * 100
    f1 = np.array([r["f1"] for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(9.3, 5.7), dpi=230)
    y = np.arange(len(rows))[::-1]
    colors = ["#c7d5d1", "#d7dfdd", "#b6cdc8", "#b6cdc8", "#a4c4bd", "#a4c4bd", "#a4c4bd", "#7eaaa1", TEAL]
    gold_colors = ["#e7d7bd", "#e7d7bd", "#e7d7bd", "#e7d7bd", "#e7d7bd", "#e7d7bd", "#e7d7bd", "#e0c391", GOLD]
    for i in range(len(rows)):
        ax.barh(y[i] + 0.17, em[i], height=0.32, color=colors[i], edgecolor="none", zorder=3)
        ax.barh(y[i] - 0.17, f1[i], height=0.32, color=gold_colors[i], edgecolor="none", zorder=3)
        ax.text(em[i] + 1.2, y[i] + 0.17, f"{em[i]:.1f}", va="center", fontsize=8.8, color=INK, weight="bold" if i == len(rows) - 1 else "normal")
        ax.text(f1[i] + 1.2, y[i] - 0.17, f"{f1[i]:.1f}", va="center", fontsize=8.8, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10.0)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.get_yticklabels()[-1].set_color(TEAL)
    ax.set_xlim(0, 103)
    ax.set_xlabel("百分比（%），越高越好")
    ax.set_title("留出测试集总体性能（n=360）", loc="left", color=INK, weight="bold", pad=12)
    ax.grid(axis="x", color="#d7dfdb", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=TEAL, label="EM（精确匹配）"), Patch(facecolor=GOLD, label="F1（答案集合）")],
              loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(1.0, -0.025), fontsize=9.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_overall.png", dpi=230)
    plt.close(fig)


def fig3_hopwise():
    table = REPORT["table_rows"]
    selected = [table[0], table[1], table[7], table[8]]
    labels = ["稠密检索 BGE top-1", "仅 Qwen 路径规划", "HybPath 基座评分器", "HybPath 完整方法"]
    colors = ["#9baaa7", GOLD, "#6d9da6", TEAL]
    styles = [(0, (3, 1.5)), "-", "-", "-"]
    widths = [1.5, 1.5, 1.8, 2.7]
    markers = ["o", "s", "^", "D"]
    offsets = [
        [(0, 6), (0, -17), (0, 7)],
        [(0, 6), (0, 6), (0, 7)],
        [(0, 6), (-39, -10), (-44, 5)],
        [(0, 7), (0, 7), (0, 8)],
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.9), dpi=230)
    x = np.array([1, 2, 3])
    for i, row in enumerate(selected):
        vals = np.array([row["hop1"], row["hop2"], row["hop3"]]) * 100
        ax.plot(x, vals, color=colors[i], lw=widths[i], linestyle=styles[i], marker=markers[i], ms=6.5 if i < 3 else 7.5, mec="white", mew=1.0, label=labels[i], zorder=3 + i)
        for xi, val, off in zip(x, vals, offsets[i]):
            ax.annotate(f"{val:.1f}", (xi, val), xytext=off, textcoords="offset points", ha="center" if abs(off[0]) < 2 else "right", va="bottom" if off[1] > 0 else "top", fontsize=8.1, color=colors[i], weight="bold" if i == 3 else "normal")
    ax.set_xticks(x, ["1-hop 单跳", "2-hop 两跳", "3-hop 三跳"])
    ax.set_xlim(0.72, 3.28)
    ax.set_ylim(0, 104)
    ax.set_ylabel("EM（%），每跳 n=120")
    ax.set_title("不同推理深度的精确匹配率", loc="left", weight="bold", pad=12)
    ax.grid(axis="y", color="#d7dfdb", lw=0.7)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.7, labelspacing=0.65)
    ax.text(3.22, 9, "3-hop 仍是瓶颈", ha="right", fontsize=8.5, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_hopwise.png", dpi=230)
    plt.close(fig)


def fig4_reliability():
    c = REPORT["calibrated_final"]
    cal = [json.loads(line) for line in (ROOT / "artifacts" / "runs" / "final" / "test_hyb_full_calibrated.jsonl").open(encoding="utf-8") if line.strip()]
    rel = LogisticCalibrator.load(ROOT / "artifacts" / "calibration_hopwise" / "reliability.json")
    probs = np.array(rel.predict_proba([feature_vector(t["features"]) for t in cal]))
    raw = np.array([t["features"]["raw_posterior"] for t in cal])
    y = np.array([int(t["exact_match"]) for t in cal])
    thr = c["threshold_from_dev"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.75), dpi=230, gridspec_kw={"wspace": 0.31})
    ax = axes[0]
    bins = np.array_split(np.argsort(raw), 10)
    rx = [raw[b].mean() for b in bins]; ry = [y[b].mean() for b in bins]
    ax.plot([0, 1], [0, 1], ls=":", color="#8c9996", lw=1.2, label="完美校准", zorder=1)
    ax.plot(rx, ry, color=GOLD, marker="o", lw=1.7, ms=4.5, label="校准前（基座 softmax）", zorder=2)
    bins2 = np.array_split(np.argsort(probs), 10)
    cx = [probs[b].mean() for b in bins2]; cy = [y[b].mean() for b in bins2]
    ax.plot(cx, cy, color=TEAL, marker="o", lw=2.2, ms=4.8, label="校准后（逐题置信度）", zorder=3)
    ax.set_xlim(0, 1.03); ax.set_ylim(0, 1.045)
    ax.set_xlabel("平均预测正确概率（等频 10 箱）")
    ax.set_ylabel("实际精确匹配率")
    ax.set_title("(a) 可靠性图  |  ECE：35.9% → 5.4%", loc="left", weight="bold", pad=11, fontsize=11.4)
    ax.grid(color="#d7dfdb", lw=0.6)
    ax.legend(loc="lower right", frameon=False, fontsize=8.2)
    ax = axes[1]
    order = np.argsort(-probs, kind="mergesort")
    cov = np.arange(1, len(probs) + 1) / len(probs)
    risk = 1 - np.cumsum(y[order]) / np.arange(1, len(probs) + 1)
    ax.plot(np.r_[0, cov], np.r_[0, risk], color=TEAL, lw=2.3, label="校准置信度排序")
    cov_op = c["selective"]["coverage"]
    risk_op = c["selective"]["selective_risk"]
    ax.scatter([cov_op], [risk_op], s=54, color=GOLD, zorder=5, edgecolor="white", linewidth=1.0)
    ax.annotate(f"τ = {thr:.4f}\n覆盖 {cov_op*100:.1f}% · 风险 {risk_op*100:.1f}%", xy=(cov_op, risk_op), xytext=(0.50, 0.265), fontsize=8.8, color=INK, arrowprops=dict(arrowstyle="-", color=GOLD, lw=1.1))
    ax.axhline(0.10, ls="--", color=ROSE, lw=1.1, alpha=0.8)
    ax.text(0.99, 0.107, "目标选择性风险 10%", color=ROSE, ha="right", va="bottom", fontsize=8.2)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 0.72)
    ax.set_xlabel("覆盖率（回答的问题比例）")
    ax.set_ylabel("选择性风险（已回答中错误比例）")
    ax.set_title("(b) 风险—覆盖曲线", loc="left", weight="bold", pad=11)
    ax.grid(color="#d7dfdb", lw=0.6)
    ax.text(0.025, 0.965, f"AUROC = {c['risk_coverage']['auroc']:.3f}\nAURC = {c['risk_coverage']['aurc']:.3f}", transform=ax.transAxes, ha="left", va="top", fontsize=8.7, color=GREY, linespacing=1.5)
    for a in axes:
        a.set_aspect("auto")
        for side in ["top", "right"]:
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_reliability.png", dpi=230)
    plt.close(fig)


if __name__ == "__main__":
    fig1_architecture()
    fig2_overall()
    fig3_hopwise()
    fig4_reliability()
    print("saved figures to", OUT)
