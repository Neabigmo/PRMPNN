# -*- coding: utf-8 -*-
"""生成纯中性骨架设定下的全套清晰出版级图表（零双轨代号、零版本号、零晦涩黑话、零文字重叠）。"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Wedge

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "artifacts" / "eval" / "final_test"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for f in font_manager.findSystemFonts():
    fl = f.lower()
    if "msyh" in fl or "simhei" in fl or "dengxian" in fl:
        font_manager.fontManager.addfont(f)

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "DengXian", "SimHei", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.8,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
})

NAVY = "#0F2942"
BLUE = "#1D6FA5"
SKY = "#5AA9E6"
TEAL = "#0D8A6A"
LIGHT_TEAL = "#63C2A6"
AMBER = "#D97706"
RED = "#C0392B"
SLATE = "#64748B"
GRAY = "#94A3B8"

rep = json.loads((EVAL / "FINAL_TEST_REPORT.json").read_text(encoding="utf-8"))
ext = json.loads((EVAL / "external_baselines_test205_freerunning.json").read_text(encoding="utf-8"))
exp = json.loads((EVAL / "multidim_explorations_test205.json").read_text(encoding="utf-8"))


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print(f"Saved {name}")


def _box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=BLUE, lw=1.6,
         tc=NAVY, ft=10.2, fb=8.4, rad=0.02, title_y=0.74, body_y=0.33):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=ft, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                fontsize=fb, color="#1E293B", linespacing=1.32, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=ft, fontweight="bold", color=tc, zorder=3)


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.9, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=4,
    )
    ax.add_patch(arr)


# ==============================================================================
# 图 1：研究动机对比（全参数从头重训 vs 冻结单侧先验 + 轻量跨界面校正）
# ==============================================================================
def make_fig01_motivation():
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 左栏：传统路线
    ax.add_patch(FancyBboxPatch(
        (0.015, 0.04), 0.452, 0.91,
        boxstyle="round,pad=0.010,rounding_size=0.025",
        facecolor="#FFF8F6", edgecolor="#F5B7B1", linewidth=1.5, zorder=1))
    ax.text(0.241, 0.895, "传统路线：端到端全参数从头训练", ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=RED)
    ax.text(0.241, 0.835, "代表模型：NA-MPNN (229 万参数) / LigandMPNN (262 万参数)",
            ha="center", va="center", fontsize=9.2, color=SLATE)

    _box(ax, 0.042, 0.59, 0.398, 0.17,
         "蛋白–RNA 复合物晶体结构稀缺（1,641 个训练样本）",
         "远少于单体蛋白结构库（>2 万）或结构预测蒸馏库（>4.5 万）",
         fc="#FFFFFF", ec=RED, tc=RED, ft=9.7, fb=8.3)
    _arrow(ax, 0.241, 0.58, 0.241, 0.46, color=RED, lw=2.0)
    _box(ax, 0.042, 0.28, 0.398, 0.17,
         "百万级参数需在小样本上同时从零学习两件事",
         "① 单链内部折叠与碱基配对规律  +  ② 跨分子界面相互作用",
         fc="#FDEDEC", ec=RED, tc="#922B21", ft=9.7, fb=8.3)
    _arrow(ax, 0.241, 0.27, 0.241, 0.215, color=RED, lw=2.0)
    _box(ax, 0.042, 0.075, 0.398, 0.125,
         "后果：丢失单体预训练先验，小样本过拟合（RNA 恢复率反降 >10 pp）",
         "", fc="#FFFFFF", ec=RED, tc="#922B21", ft=8.4)

    # 中间 VS
    ax.add_patch(Circle((0.50, 0.50), 0.028, facecolor=NAVY, edgecolor="white", lw=2, zorder=5))
    ax.text(0.50, 0.50, "VS", ha="center", va="center", fontsize=10.2, fontweight="bold", color="white", zorder=6)

    # 右栏：本研究路线
    ax.add_patch(FancyBboxPatch(
        (0.533, 0.04), 0.452, 0.91,
        boxstyle="round,pad=0.010,rounding_size=0.025",
        facecolor="#F2FBF8", edgecolor="#76D7C4", linewidth=1.6, zorder=1))
    ax.text(0.759, 0.895, "本研究路线（PRMPNN）：冻结双单侧先验 + 跨界面适配",
            ha="center", va="center", fontsize=11.8, fontweight="bold", color="#0B5345")
    ax.text(0.759, 0.835, "仅训练 21,938 个适配参数（约为端到端模型的 1/110）",
            ha="center", va="center", fontsize=9.2, color=TEAL, fontweight="bold")

    _box(ax, 0.548, 0.59, 0.168, 0.17, "冻结 ProteinMPNN",
         "保留全部预训练权重\n负责蛋白单链折叠",
         fc="#EBF5FB", ec=BLUE, tc=BLUE, ft=9.3, fb=8.0)
    _box(ax, 0.802, 0.59, 0.168, 0.17, "冻结 RNA-MPNN",
         "保留全部预训练权重\n负责 RNA 螺旋与茎环",
         fc="#F4ECF7", ec="#6C3483", tc="#6C3483", ft=9.3, fb=8.0)
    _arrow(ax, 0.632, 0.58, 0.715, 0.46, color=BLUE, lw=1.9)
    _arrow(ax, 0.886, 0.58, 0.803, 0.46, color="#6C3483", lw=1.9)
    _arrow(ax, 0.722, 0.655, 0.796, 0.655, color=TEAL, lw=1.7, style="<->")
    ax.text(0.759, 0.715, "单侧缺失\n跨界面信息", ha="center", va="center",
            fontsize=7.8, color=TEAL, fontweight="bold")

    _box(ax, 0.548, 0.28, 0.422, 0.17,
         "轻量级双侧跨界面适配模块（蛋白 12,221 + RNA 9,717 参数）",
         "仅用小数据补齐单侧缺失的跨分子几何距离、静电、氢键与配对约束",
         fc="#D1F2EB", ec=TEAL, tc="#0B5345", ft=9.5, fb=8.2)
    _arrow(ax, 0.759, 0.27, 0.759, 0.215, color=TEAL, lw=2.0)
    _box(ax, 0.548, 0.075, 0.422, 0.125,
         "效果：100% 保留单链先验，Test-205 全部 12 项任务一致正向提升",
         "", fc="#FFFFFF", ec=TEAL, tc="#0B5345", ft=8.4)

    _save(fig, "clean_fig01_motivation")


# ==============================================================================
# 图 2：PRMPNN 完整前向计算流程框图（纯中性骨架，数学符号规范渲染）
# ==============================================================================
def make_fig02_pipeline():
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    headers = [
        (0.008, 0.220, "步骤 1：中性骨架与局部标架"),
        (0.245, 0.232, "步骤 2：编码端节点特征修正"),
        (0.494, 0.246, "步骤 3：因果自回归与候选物理特征"),
        (0.757, 0.235, "步骤 4：共享打分网络与残差输出"),
    ]
    for sx, sw, st in headers:
        ax.add_patch(FancyBboxPatch(
            (sx, 0.90), sw, 0.075,
            boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=NAVY, edgecolor="none"))
        ax.text(sx + sw / 2, 0.937, st, ha="center", va="center",
                color="white", fontsize=9.6, fontweight="bold")

    # 列 1
    _box(ax, 0.010, 0.58, 0.216, 0.275,
         "蛋白中性主链输入",
         "4 个主链原子 $\\{\\mathrm{N, C_\\alpha, C, O}\\}$\n+ 解析虚拟 $\\mathrm{C_\\beta^*}$ 坐标\n局部正交标架 $(\\mathbf{o}_i^P, \\mathbf{R}_i^P)$\n冻结先验 $\\rightarrow \\mathbf{h}_i^{P,0} \\in \\mathbb{R}^{128}$",
         fc="#EBF5FB", ec=BLUE, tc=BLUE, ft=9.4, fb=7.8, title_y=0.82, body_y=0.37)
    _box(ax, 0.010, 0.25, 0.216, 0.280,
         "RNA 中性糖–磷酸输入",
         "12 个糖–磷酸骨架重原子\n(不含任何碱基环原子)\n核糖正交标架 $(\\mathbf{o}_j^R, \\mathbf{R}_j^R)$\n冻结先验 $\\rightarrow \\mathbf{h}_j^{R,0} \\in \\mathbb{R}^{128}$",
         fc="#E8F8F5", ec=TEAL, tc="#0B5345", ft=9.4, fb=7.8, title_y=0.82, body_y=0.37)
    _box(ax, 0.010, 0.045, 0.216, 0.155,
         "严格无泄漏约束",
         "待设计位点真实侧链/碱基坐标\n与未解码序列全程不可见",
         fc="#FEF9E7", ec=AMBER, tc="#9A7D0A", ft=9.1, fb=7.8)

    # 列 2
    _box(ax, 0.247, 0.565, 0.228, 0.290,
         "蛋白节点残差模块 (9,808 参数)",
         "跨分子距离–方向特征 $\\mathbf{e}_i^P$\n拼接 $\\mathbf{W}_h\\,\\mathrm{LN}(\\mathbf{h}_i^{P,0}) \\in \\mathbb{R}^{16}$\nMLP ($\\rightarrow 32 \\rightarrow 32 \\rightarrow 128$)\n输出 $\\tilde{\\mathbf{h}}_i^{P,0} = \\mathbf{h}_i^{P,0} + \\Delta\\mathbf{h}_i^P$",
         fc="#FFFFFF", ec=BLUE, tc=NAVY, ft=9.1, fb=7.7, title_y=0.82, body_y=0.37)
    _box(ax, 0.247, 0.225, 0.228, 0.290,
         "RNA 节点残差模块 (6,872 参数)",
         "碱基四参考点距离–方向 $\\mathbf{e}_j^R$\n拼接 $\\mathbf{W}_h\\,\\mathrm{LN}(\\mathbf{h}_j^{R,0}) \\in \\mathbb{R}^{16}$\nMLP ($\\rightarrow 20 \\rightarrow 20 \\rightarrow 128$)\n经接触门控 $g_{\\mathrm{base},j}$ 注入 $\\tilde{\\mathbf{h}}_j^{R,0}$",
         fc="#FFFFFF", ec=TEAL, tc=NAVY, ft=9.1, fb=7.7, title_y=0.82, body_y=0.37)
    ax.text(0.361, 0.105,
            "零初始化 + $\\tanh$ 幅度上限\n非界面位点 $\\Delta\\mathbf{h}=\\mathbf{0}$，严格等价原先验",
            ha="center", va="center", fontsize=7.9, color="#334155",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    # 列 3
    _box(ax, 0.496, 0.615, 0.242, 0.240,
         "按步序 $r$ 的因果自回归解码",
         "步序 $r = 0 \\dots T-1$ 依次生成\n可见集 $\\mathcal{V}(r)=\\mathcal{F} \\cup \\{\\mathrm{rank}<r\\}$\n冻结解码器输出先验 $\\ell_{u_r,a}^{\\mathrm{prior}}$",
         fc="#F8FAFC", ec=NAVY, tc=NAVY, ft=9.2, fb=7.7, title_y=0.80, body_y=0.36)
    _box(ax, 0.496, 0.325, 0.242, 0.245,
         "蛋白 20 种候选氨基酸物理特征",
         "训练集 $M_P=8$ 标准构象刚体变换\n对 RNA 磷酸骨架与已解码碱基计算：\n位阻排斥、静电、偶极、氢键、芳香堆积",
         fc="#EBF5FB", ec=BLUE, tc=NAVY, ft=9.1, fb=7.6, title_y=0.80, body_y=0.36)
    _box(ax, 0.496, 0.045, 0.242, 0.238,
         "RNA 4 种候选碱基物理特征",
         "① 主链 N/O 氢键 + $\\mathrm{C_\\alpha\\!\\to\\!C_\\beta^*}$ 方向加权\n② 碱基–蛋白距离软门控 $g_{\\mathrm{base},j}$\n③ 已可见伙伴 $j^*$ 配对项 $w_{\\mathrm{pair}}(j,b)$",
         fc="#E8F8F5", ec=TEAL, tc="#0B5345", ft=9.1, fb=7.6, title_y=0.80, body_y=0.36)

    # 列 4
    _box(ax, 0.759, 0.475, 0.231, 0.380,
         "权值共享候选打分 MLP\n(蛋白 2,413 / RNA 2,845 参数)",
         "对所有候选 $a \\in \\{1\\dots V\\}$ 共享权重：\n输入 $[\\bar{\\mathbf{f}}_{i,a},\\, \\tilde{\\mathbf{f}}_{i,a},\\, p_{i,a}^{\\mathrm{prior}},\\, H_i,\\, \\rho_i]$\n$\\mathrm{Linear}(d_{\\mathrm{in}}\\!\\to\\!36)\\!\\to\\!\\mathrm{SiLU}$\n$\\to\\!\\mathrm{Linear}(36\\!\\to\\!18)\\!\\to\\!1 \\Rightarrow \\hat{u}_{i,a}$",
         fc="#FFFFFF", ec=NAVY, tc=NAVY, ft=9.0, fb=7.7, title_y=0.80, body_y=0.34)
    _box(ax, 0.759, 0.045, 0.231, 0.365,
         "置信度调节与残差对数几率输出",
         "$\\ell_{i,a}^{\\mathrm{final}} = \\ell_{i,a}^{\\mathrm{prior}} + w_{\\mathrm{conf}} B\\tanh(\\hat{u}_{i,a}/B)$\n• 先验高置信时 $w_{\\mathrm{conf}}$ 自动衰减\n• 采样 $\\hat{s}_{u_r} \\sim \\mathrm{softmax}(\\ell^{\\mathrm{final}}/\\tau)$\n• 写入前缀缓存供后续步使用",
         fc="#FEF9E7", ec=AMBER, tc="#7D6608", ft=9.0, fb=7.6, title_y=0.82, body_y=0.35)

    # 连接箭头
    _arrow(ax, 0.228, 0.71, 0.245, 0.71, color=BLUE)
    _arrow(ax, 0.228, 0.39, 0.245, 0.37, color=TEAL)
    _arrow(ax, 0.477, 0.70, 0.494, 0.73, color=NAVY)
    _arrow(ax, 0.477, 0.37, 0.494, 0.68, color=TEAL)
    _arrow(ax, 0.617, 0.613, 0.617, 0.573, color=NAVY)
    _arrow(ax, 0.617, 0.323, 0.617, 0.286, color=TEAL)
    _arrow(ax, 0.740, 0.72, 0.757, 0.68, color=NAVY)
    _arrow(ax, 0.740, 0.44, 0.757, 0.60, color=BLUE)
    _arrow(ax, 0.740, 0.16, 0.757, 0.52, color=TEAL)
    _arrow(ax, 0.874, 0.472, 0.874, 0.415, color=AMBER, lw=2.1)

    _save(fig, "clean_fig02_pipeline")


# ==============================================================================
# 图 3：局部几何标架与跨界面物理计算图解（零重叠、规范数学符号）
# ==============================================================================
def make_fig03_geometry_physics():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for ax in (ax1, ax2):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7.4)
        ax.set_aspect("equal")
        ax.axis("off")

    # 左图：蛋白侧
    ax1.add_patch(FancyBboxPatch((0.15, 0.15), 9.7, 7.1, boxstyle="round,pad=0.08,rounding_size=0.25",
                                 facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2))
    ax1.text(5.0, 6.82, "A. 蛋白侧：局部正交标架与 20 种候选构象跨界面物理打分",
             ha="center", va="center", fontsize=10.6, fontweight="bold", color=NAVY)

    p_n, p_ca, p_c, p_o = (1.2, 2.1), (2.3, 2.9), (3.4, 2.1), (3.5, 1.05)
    p_cb = (2.65, 4.35)
    ax1.plot([p_n[0], p_ca[0], p_c[0], p_o[0]], [p_n[1], p_ca[1], p_c[1], p_o[1]],
             "-", color="#334155", lw=2.6, zorder=3)
    ax1.plot([p_ca[0], p_cb[0]], [p_ca[1], p_cb[1]], "--", color=BLUE, lw=2.2, zorder=3)
    for pt, col in [(p_n, BLUE), (p_ca, NAVY), (p_c, "#475569"), (p_o, RED), (p_cb, BLUE)]:
        ax1.add_patch(Circle(pt, 0.19, facecolor=col, edgecolor="white", lw=1.2, zorder=5))
    ax1.text(p_n[0] - 0.55, p_n[1] - 0.42, "N (+0.28e)", fontsize=8.3, color=BLUE, fontweight="bold")
    ax1.text(p_ca[0] - 1.75, p_ca[1] + 0.25, "$\\mathrm{C_\\alpha}\\;(\\mathbf{o}_i^P, \\mathbf{R}_i^P)$",
             fontsize=8.8, color=NAVY, fontweight="bold")
    ax1.text(p_o[0] + 0.25, p_o[1], "O (-0.50e)", fontsize=8.3, color=RED, fontweight="bold", va="center")
    ax1.text(p_cb[0] - 1.95, p_cb[1] + 0.15, "虚拟 $\\mathrm{C_\\beta^*}$",
             fontsize=8.8, color=BLUE, fontweight="bold")

    cand_pos = (4.45, 5.15)
    cand_neg = (4.45, 3.25)
    ax1.plot([p_cb[0], cand_pos[0]], [p_cb[1], cand_pos[1]], "-", color=TEAL, lw=2.2)
    ax1.plot([p_cb[0], cand_neg[0]], [p_cb[1], cand_neg[1]], ":", color=RED, lw=2.0)
    ax1.add_patch(Circle(cand_pos, 0.22, facecolor=TEAL, edgecolor="white", lw=1.2, zorder=5))
    ax1.add_patch(Circle(cand_neg, 0.21, facecolor=RED, edgecolor="white", lw=1.2, zorder=5))
    ax1.text(cand_pos[0] - 2.35, cand_pos[1] + 0.52, "候选正电侧链 (K/R, $q=+1$)",
             fontsize=8.2, color=TEAL, fontweight="bold")
    ax1.text(cand_neg[0] - 0.35, cand_neg[1] - 0.62, "候选负电侧链 (D/E, $q=-1$)",
             fontsize=8.2, color=RED, fontweight="bold", ha="center")

    r_p, r_op1, r_op2, r_o2 = (8.1, 4.35), (7.15, 5.15), (7.15, 3.35), (8.3, 2.35)
    ax1.plot([r_op1[0], r_p[0], r_op2[0]], [r_op1[1], r_p[1], r_op2[1]], "-", color="#7D3C98", lw=2.4)
    ax1.plot([r_p[0], r_o2[0]], [r_p[1], r_o2[1]], "-", color="#7D3C98", lw=2.0)
    for pt, lb in [(r_p, "P"), (r_op1, "OP1 (-0.5e)"), (r_op2, "OP2 (-0.5e)"), (r_o2, "核糖 O2'")]:
        ax1.add_patch(Circle(pt, 0.20, facecolor="#8E44AD", edgecolor="white", lw=1.2, zorder=5))
        ax1.text(pt[0] + 0.26, pt[1], lb, fontsize=8.2, color="#5B2C6F", fontweight="bold", va="center")

    _arrow(ax1, cand_pos[0] + 0.26, cand_pos[1], r_op1[0] - 0.26, r_op1[1], color=TEAL, lw=1.9, style="<->")
    ax1.text(5.88, 5.55, "静电吸引+氢键 ($-q_s q_k>0$)",
             ha="center", fontsize=7.8, color=TEAL, fontweight="bold")
    _arrow(ax1, cand_neg[0] + 0.26, cand_neg[1], r_op2[0] - 0.26, r_op2[1], color=RED, lw=1.9, style="<->", ls="--")
    ax1.text(5.80, 3.62, "同号负电排斥 ($-q_s q_k < 0$)",
             ha="center", fontsize=7.9, color=RED, fontweight="bold")

    ax1.text(5.0, 0.55,
             "刚体变换 $\\mathbf{x}_{i,a,m,s} = \\mathbf{o}_i^P + \\mathbf{R}_i^P \\boldsymbol{\\xi}_{a,m,s}$，在 $M_P=8$ 个标准构象中取最优相容构象",
             ha="center", va="center", fontsize=8.1, color="#1E293B",
             bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#94A3B8"))

    # 右图：RNA 侧
    ax2.add_patch(FancyBboxPatch((0.15, 0.15), 9.7, 7.1, boxstyle="round,pad=0.08,rounding_size=0.25",
                                 facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2))
    ax2.text(5.0, 6.82, "B. RNA 侧：无侧链坐标下的方向角加权与双链互补配对",
             ha="center", va="center", fontsize=10.6, fontweight="bold", color=NAVY)

    ca2, cb2 = (1.35, 4.95), (2.55, 4.45)
    ax2.add_patch(Wedge(cb2, 2.9, -32, 16, facecolor="#D6EAF8", edgecolor=SKY, lw=1.0, alpha=0.55, zorder=2))
    ax2.plot([ca2[0], cb2[0]], [ca2[1], cb2[1]], "-", color=BLUE, lw=2.8, zorder=4)
    _arrow(ax2, cb2[0], cb2[1], 4.35, 3.72, color=BLUE, lw=2.0)
    ax2.add_patch(Circle(ca2, 0.18, facecolor=NAVY, edgecolor="white", zorder=5))
    ax2.add_patch(Circle(cb2, 0.20, facecolor=BLUE, edgecolor="white", zorder=5))
    ax2.text(0.65, 5.45, "蛋白 $\\mathrm{C_\\alpha \\to C_\\beta^*}$\n单位方向轴 $\\hat{\\mathbf{u}}_p$",
             fontsize=8.3, color=BLUE, fontweight="bold")
    ax2.text(3.55, 5.05, "距离 $d_{sp}$, 夹角 $\\theta_{sp}$\n权重 $W(d_{sp}, \\cos\\theta_{sp})$",
             fontsize=8.0, color="#1B4F72", fontweight="bold")

    c1_j = (6.35, 3.68)
    ax2.add_patch(Circle(c1_j, 0.20, facecolor=TEAL, edgecolor="white", zorder=5))
    ax2.add_patch(FancyBboxPatch((4.50, 3.18), 1.32, 1.00, boxstyle="round,pad=0.04,rounding_size=0.14",
                                 facecolor="#D1F2EB", edgecolor=TEAL, lw=1.8, zorder=4))
    ax2.text(5.16, 3.68, "候选碱基\n$b\\in\\{\\mathrm{A,C,G,U}\\}$",
             ha="center", va="center", fontsize=7.7, color="#0B5345", fontweight="bold", zorder=5)
    ax2.plot([c1_j[0], 5.86], [c1_j[1], 3.68], "-", color=TEAL, lw=2.3, zorder=4)
    ax2.text(6.65, 3.68, "核糖 $\\mathrm{C1'}$ ($\\mathbf{o}_j^R$)",
             fontsize=8.3, color="#0B5345", fontweight="bold", va="center")

    c1_p = (6.35, 1.55)
    ax2.add_patch(Circle(c1_p, 0.20, facecolor="#6C3483", edgecolor="white", zorder=5))
    ax2.add_patch(FancyBboxPatch((4.50, 1.08), 1.32, 0.94, boxstyle="round,pad=0.04,rounding_size=0.14",
                                 facecolor="#EBDEF0", edgecolor="#6C3483", lw=1.6, zorder=4))
    ax2.text(5.16, 1.55, "配对位点 $j^*$\n(已可见 $\\hat{s}_{j^*}$)",
             ha="center", va="center", fontsize=7.6, color="#4A235A", fontweight="bold", zorder=5)
    ax2.plot([c1_p[0], 5.86], [c1_p[1], 1.55], "-", color="#6C3483", lw=2.1, zorder=4)
    _arrow(ax2, 5.16, 3.12, 5.16, 2.08, color="#6C3483", lw=1.8, style="<->")
    ax2.text(8.05, 2.48, "互补打分 $w_{\\mathrm{pair}}(j,b)$:\nA–U / G–C (+1.0)\nG$\\cdot$U (+0.35), 错配 (-1.0)",
             ha="center", va="center", fontsize=7.8, color="#4A235A", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#F5EEF8", edgecolor="#AF7AC5"))

    ax2.text(5.0, 0.52,
             "配合碱基–蛋白主链距离软门控 $g_{\\mathrm{base},j}\\in[0,1]$：纯磷酸骨架接触位点自动衰减扰动",
             ha="center", va="center", fontsize=8.1, color="#1E293B",
             bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#94A3B8"))

    fig.tight_layout(w_pad=1.2)
    _save(fig, "clean_fig03_geometry_physics")


# ==============================================================================
# 图 4：Test-205 独立测试集主结果（100% 纯中性骨架线，12 个任务条件）
# ==============================================================================
def make_fig04_main_results():
    rows = {r["condition"]: r for r in rep["tables"]["tierA"]}
    order = [
        ("interface_region|joint|rna_first/protein", "界面联合设计 (先RNA后蛋白) · 蛋白"),
        ("interface_region|protein_only|protein_first/protein", "界面单侧设计 (固定RNA设计蛋白) · 蛋白"),
        ("global|protein_only|protein_first/protein", "全链单侧设计 (固定RNA设计蛋白) · 蛋白"),
        ("interface_region|joint|alternating/protein", "界面联合设计 (双侧交替解码) · 蛋白"),
        ("interface_region|joint|joint_random/protein", "界面联合设计 (双侧随机顺序) · 蛋白"),
        ("global|joint|joint_random/protein", "全链联合设计 (双侧随机顺序) · 蛋白"),
        ("interface_region|joint|joint_random/rna", "界面联合设计 (双侧随机顺序) · RNA"),
        ("global|rna_only|rna_first/rna", "全链单侧设计 (固定蛋白设计RNA) · RNA"),
        ("global|joint|joint_random/rna", "全链联合设计 (双侧随机顺序) · RNA"),
        ("interface_region|joint|alternating/rna", "界面联合设计 (双侧交替解码) · RNA"),
        ("interface_region|joint|rna_first/rna", "界面联合设计 (先RNA后蛋白) · RNA"),
        ("interface_region|rna_only|rna_first/rna", "界面单侧设计 (固定蛋白设计RNA) · RNA"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    plt.subplots_adjust(left=0.27, right=0.98, top=0.88, bottom=0.12, wspace=0.26)

    y = np.arange(len(order))[::-1]
    ax1.axhspan(5.5, 11.6, facecolor="#EBF5FB", alpha=0.55, zorder=0)
    ax1.axhspan(-0.6, 5.5, facecolor="#E8F8F5", alpha=0.55, zorder=0)
    ax1.axvline(0.0, color="#334155", lw=1.2, ls="--", zorder=1)

    for yi, (ck, label) in zip(y, order):
        r = rows[ck]
        d = r["iface5A_pp"]
        lo, hi = r["iface5A_ci95"]
        sig = r["sig"]
        is_p = ck.endswith("/protein")
        col = (BLUE if is_p else TEAL) if sig else "#64748B"
        mk = "o" if is_p else "D"
        ax1.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt=mk, color=col, ecolor=col,
                     elinewidth=1.9, capsize=3.2, ms=6.2, zorder=3)
        star = " *" if sig else ""
        ax1.text(hi + 0.22, yi, f"{d:+.2f} pp ({r['iface5A_rep_reg']}){star}",
                 va="center", ha="left", fontsize=8.1,
                 fontweight="bold" if sig else "normal", color=col)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lb for _, lb in order], fontsize=8.7, fontweight="bold", color=NAVY)
    ax1.set_xlim(-1.8, 15.2)
    ax1.set_ylim(-0.6, 11.6)
    ax1.set_xlabel("Test-205 5Å 界面序列恢复率提升 Δ (pp，73 独立结构簇 Bootstrap 95% CI)",
                   fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title("A. 相对同输入冻结单侧先验的净增益（12/12 全正，8/12 显著*）",
                  fontsize=10.6, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)

    rna_conds = [
        ("interface_region|joint|joint_random/rna", "界面联合\n(随机序)"),
        ("interface_region|rna_only|rna_first/rna", "界面单侧\n(rna_only)"),
        ("global|joint|joint_random/rna", "全链联合\n(global)"),
        ("interface_region|joint|alternating/rna", "界面联合\n(交替序)"),
        ("interface_region|joint|rna_first/rna", "界面联合\n(RNA优先)"),
    ]
    xr = np.arange(len(rna_conds))
    w = 0.36
    v_if = [rows[k]["iface5A_pp"] for k, _ in rna_conds]
    v_br = [rows[k]["br4A_pp"] for k, _ in rna_conds]
    ax2.bar(xr - w / 2, v_if, w * 0.92, color="#94A3B8", edgecolor=NAVY, lw=0.7,
            label="5Å 整体界面（含 42% 纯磷酸接触位点）")
    ax2.bar(xr + w / 2, v_br, w * 0.92, color=TEAL, edgecolor=NAVY, lw=0.7,
            label="≤4.0Å 碱基直接接触蛋白位点")
    for x0, v in zip(xr - w / 2, v_if):
        ax2.text(x0 - 0.02, v + 0.04, f"+{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
    for x0, v in zip(xr + w / 2, v_br):
        ax2.text(x0 + 0.02, v + 0.04, f"+{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0B5345")

    ax2.set_xticks(xr)
    ax2.set_xticklabels([lb for _, lb in rna_conds], fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 2.28)
    ax2.set_ylabel("Test-205 RNA 恢复率提升 Δ (pp)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("B. 剥离纯磷酸骨架稀释后，碱基直接接触区增益更高",
                  fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    _save(fig, "clean_fig04_main_results")


# ==============================================================================
# 图 5：同数据集从头重训基线横向对比（纯中性骨架口径）+ 73 独立结构簇泛化分布
# ==============================================================================
def make_fig05_baselines_and_clusters():
    S = ext["summaries"]
    pr_rows = {r["condition"]: r for r in rep["tables"]["tierA"]}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.8),
                                        gridspec_kw={"width_ratios": [1.12, 1.10, 1.02]})
    plt.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.16, wspace=0.26)

    p_conds = [
        ("interface_region|joint|alternating/protein", "界面联合\n(交替)"),
        ("interface_region|joint|joint_random/protein", "界面联合\n(随机)"),
        ("interface_region|protein_only|protein_first/protein", "界面单侧\n(蛋白)"),
        ("global|protein_only|protein_first/protein", "全链单侧\n(蛋白)"),
    ]
    xp = np.arange(len(p_conds))
    wp = 0.20
    p_series = [
        ("冻结单侧先验\n(0 新增参数)", [pr_rows[c]["iface5A_before_acc"] for c, _ in p_conds], GRAY),
        ("NA-MPNN 同数据重训\n(229 万参数)", [S["na_mpnn_retrained_same_data"][c]["iface5A_model_acc_macro"] for c, _ in p_conds], SKY),
        ("LigandMPNN 同数据重训\n(262 万参数)", [S["ligandmpnn_retrained_same_data_tierA_safe"][c]["iface5A_model_acc_macro"] for c, _ in p_conds], AMBER),
        ("PRMPNN (本研究)\n(2.19 万参数)", [pr_rows[c]["iface5A_after_acc"] for c, _ in p_conds], TEAL),
    ]
    for idx, (lbl, vals, col) in enumerate(p_series):
        xi = xp + (idx - 1.5) * wp
        ax1.bar(xi, vals, wp * 0.90, color=col, label=lbl, edgecolor="white", lw=0.4)
        for x0, v in zip(xi, vals):
            ax1.text(x0, v + 0.6, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold" if idx == 3 else "normal",
                     color="#0B5345" if idx == 3 else "#334155")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lb for _, lb in p_conds], fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 46)
    ax1.set_ylabel("5Å 界面序列恢复率 (%)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title("A. 蛋白侧：同训练集 · 纯中性骨架对比", fontsize=10.2, fontweight="bold", color=NAVY)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)

    r_conds = [
        ("interface_region|joint|alternating/rna", "界面联合\n(交替)"),
        ("interface_region|joint|joint_random/rna", "界面联合\n(随机)"),
        ("interface_region|rna_only|rna_first/rna", "界面单侧\n(RNA)"),
        ("global|rna_only|rna_first/rna", "全链单侧\n(RNA)"),
    ]
    xr = np.arange(len(r_conds))
    wr = 0.20
    r_series = [
        ("冻结单侧先验", [pr_rows[c]["iface5A_before_acc"] for c, _ in r_conds], GRAY),
        ("NA-MPNN 同数据重训", [S["na_mpnn_retrained_same_data"][c]["iface5A_model_acc_macro"] for c, _ in r_conds], SKY),
        ("NA-MPNN 官方预训练*", [S["na_mpnn_official_pretrained_ref"][c]["iface5A_model_acc_macro"] for c, _ in r_conds], "#9B59B6"),
        ("PRMPNN (本研究)", [pr_rows[c]["iface5A_after_acc"] for c, _ in r_conds], TEAL),
    ]
    for idx, (lbl, vals, col) in enumerate(r_series):
        xi = xr + (idx - 1.5) * wr
        ax2.bar(xi, vals, wr * 0.90, color=col, label=lbl, edgecolor="white", lw=0.4)
        for x0, v in zip(xi, vals):
            y_off = 2.6 if (idx == 2 and v < 50) else 0.8
            ax2.text(x0, v + y_off, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=6.7, fontweight="bold" if idx == 3 else "normal",
                     color="#0B5345" if idx == 3 else "#334155")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([lb for _, lb in r_conds], fontsize=8.3, fontweight="bold")
    ax2.set_ylim(0, 92)
    ax2.set_title("B. RNA 侧：超越同数据与全库预训练 NA-MPNN", fontsize=10.2, fontweight="bold", color=NAVY)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    cl_rows = rep["cluster_breakdown"]["tierA"]["interface_region|joint|joint_random/protein"]
    vals_c = sorted([r["macro_pp"] for r in cl_rows], reverse=True)
    xc = np.arange(len(vals_c))
    cols_c = [BLUE if v > 0 else ("#CBD5E1" if v == 0 else RED) for v in vals_c]
    ax3.bar(xc, vals_c, color=cols_c, width=0.82)
    ax3.axhline(0.0, color=NAVY, lw=1.0)
    n_pos = sum(v > 0 for v in vals_c)
    n_nonneg = sum(v >= 0 for v in vals_c)
    ax3.text(0.96, 0.93,
             f"Test-205 独立结构家族 (N=73 簇)：\n• 净提升簇 (>0)：{n_pos}/73 ({100*n_pos/73:.1f}%)\n• 非退化簇 (≥0)：{n_nonneg}/73 ({100*n_nonneg/73:.1f}%)\n• 单簇最高提升：+{max(vals_c):.1f} pp",
             transform=ax3.transAxes, ha="right", va="top", fontsize=8.0, color=NAVY,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor=BLUE))
    ax3.set_xlabel("73 个独立同源结构簇（按增益排序）", fontsize=9.0, fontweight="bold", color=NAVY)
    ax3.set_ylabel("簇内平均恢复率增益 Δ (pp)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax3.set_title("C. 跨未见结构家族的泛化性（蛋白侧）", fontsize=10.2, fontweight="bold", color=NAVY)
    ax3.grid(axis="y", linestyle=":", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=4, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.38, 0.99))
    _save(fig, "clean_fig05_baselines_and_clusters")


# ==============================================================================
# 图 6：可解释性实验（一）——蛋白电荷误判纠偏 + RNA 三类界面接触微区与配对完整性
# ==============================================================================
def make_fig06_charge_and_rna_zones():
    anat = exp["biophysical_anatomy"]
    grp_order = ["Pos (K/R/H)", "Neg (D/E)", "Polar (N/Q/S/T)", "Aromatic (F/Y/W)", "Hydrophobic"]
    grp_zh = ["正电\nK/R/H", "负电\nD/E", "极性\nN/Q/S/T", "芳香\nF/Y/W", "疏水\nA/V/L/I等"]
    gc = anat["protein_aa_group_counts"]
    zones = anat["rna_micro_zone_recovery"]
    pairs = anat["rna_stem_basepair_integrity"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.8),
                                        gridspec_kw={"width_ratios": [1.18, 1.14, 0.96]})
    plt.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.17, wspace=0.26)

    xg = np.arange(len(grp_order))
    wg = 0.26
    for idx, (mk, mlbl, col) in enumerate([
        ("Native", "真实晶体序列", AMBER),
        ("Frozen ProteinMPNN", "冻结 ProteinMPNN", RED),
        ("PRMPNN v4.2 (Tier-A)", "PRMPNN (中性骨架)", TEAL),
    ]):
        vals = [gc[mk][g] for g in grp_order]
        xi = xg + (idx - 1) * wg
        ax1.bar(xi, vals, wg * 0.88, color=col, label=mlbl, edgecolor="white", lw=0.4)
        for x0, v in zip(xi, vals):
            ax1.text(x0, v + 16, f"{v}", ha="center", va="bottom", fontsize=7.1, color="#1E293B")

    ax1.annotate("先验过猜负电 D/E 达 2.65 倍\n(458 vs 真实 173)\nPRMPNN 降至 134 (-71%)",
                 xy=(1.0, 495), xytext=(0.15, 860),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                 fontsize=7.8, fontweight="bold", color="#922B21",
                 bbox=dict(boxstyle="round,pad=0.24", facecolor="#FDEDEC", edgecolor=RED))
    ax1.set_xticks(xg)
    ax1.set_xticklabels(grp_zh, fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 1340)
    ax1.set_ylabel("Test-205 界面氨基酸预测频数", fontsize=9.3, fontweight="bold", color=NAVY)
    ax1.set_title("A. 蛋白侧：消除负电误判并恢复极性氢键残基", fontsize=10.1, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, facecolor="white")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)

    z_order = [
        ("phosphate_only_contact", "仅糖–磷酸接触\n(n=599, 占 42%)"),
        ("paired_dsRNA_stem_iface", "双链配对茎区\n(n=676)"),
        ("unpaired_ssRNA_base_hotspot", "单链碱基直接接触\n(n=606, 核心识别区)"),
    ]
    xz = np.arange(len(z_order))
    wz = 0.25
    for idx, (mk, mlbl, col) in enumerate([
        ("Frozen RNA-MPNN", "冻结 RNA-MPNN", GRAY),
        ("Same-Data NA-MPNN", "NA-MPNN 同数据重训", SKY),
        ("PRMPNN v4.2 (Tier-A)", "PRMPNN (中性骨架)", TEAL),
    ]):
        vals = [zones[zk][mk]["acc_pct"] for zk, _ in z_order]
        xi = xz + (idx - 1) * wz
        ax2.bar(xi, vals, wz * 0.90, color=col, label=mlbl, edgecolor="white", lw=0.4)
        for x0, v in zip(xi, vals):
            ax2.text(x0, v + 0.9, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=7.4, fontweight="bold" if idx == 2 else "normal",
                     color="#0B5345" if idx == 2 else "#334155")
    ax2.set_xticks(xz)
    ax2.set_xticklabels([lb for _, lb in z_order], fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("位点序列恢复率 (%)", fontsize=9.3, fontweight="bold", color=NAVY)
    ax2.set_title("B. RNA 侧：不扰动磷酸/茎区，增益集中于单链识别区", fontsize=10.1, fontweight="bold", color=NAVY)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    pm = [
        ("Native", "真实晶体"),
        ("Frozen RNA-MPNN", "冻结先验"),
        ("Same-Data NA-MPNN", "NA-MPNN\n同数据重训"),
        ("PRMPNN v4.2 (Tier-A)", "PRMPNN\n(中性骨架)"),
    ]
    xp = np.arange(len(pm))
    wc = [pairs[k]["wc_pct"] for k, _ in pm]
    wo = [pairs[k]["wobble_pct"] for k, _ in pm]
    mm = [pairs[k]["mismatch_pct"] for k, _ in pm]
    ax3.bar(xp, wc, 0.52, color=TEAL, label="标准配对 (A-U/G-C)")
    ax3.bar(xp, wo, 0.52, bottom=wc, color=LIGHT_TEAL, label="摆动配对 (G·U)")
    ax3.bar(xp, mm, 0.52, bottom=[a + b for a, b in zip(wc, wo)], color="#D98880", label="非互补错配")
    for x0, w0, o0 in zip(xp, wc, wo):
        ax3.text(x0, w0 / 2, f"{w0:.1f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        ax3.text(x0, w0 + o0 / 2, f"{o0:.1f}%", ha="center", va="center", fontsize=7.2, color="#0B5345", fontweight="bold")
    ax3.set_xticks(xp)
    ax3.set_xticklabels([lb for _, lb in pm], fontsize=8.0, fontweight="bold")
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("茎区配对类型占比 (%，n=525 对)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax3.set_title("C. RNA 茎区双链互补配对完整性", fontsize=10.1, fontweight="bold", color=NAVY)
    ax3.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")
    ax3.spines[["top", "right"]].set_visible(False)

    _save(fig, "clean_fig06_charge_and_rna_zones")


# ==============================================================================
# 图 7：可解释性实验（二）——模块消融 + 采样温度多样性 + 骨架坐标噪声鲁棒性
# ==============================================================================
def make_fig07_ablation_and_robustness():
    ab = exp["ablation_summary"]
    noise = exp["coordinate_noise_robustness"]
    temp = exp["temperature_diversity_pareto"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.8))
    plt.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.16, wspace=0.27)

    tasks = [
        ("joint/protein", "联合设计\n蛋白"),
        ("protein_only/protein", "单侧设计\n蛋白"),
        ("joint/rna", "联合设计\nRNA"),
        ("rna_only/rna", "单侧设计\nRNA"),
    ]
    variants = [
        ("env_only", "仅编码端节点残差 (步骤2)", SKY),
        ("phys_only", "仅解码端物理打分 (步骤3-4)", AMBER),
        ("full", "完整 PRMPNN (两阶段协同)", TEAL),
    ]
    xt = np.arange(len(tasks))
    wt = 0.26
    for idx, (vk, vlbl, col) in enumerate(variants):
        vals, lo, hi, tops = [], [], [], []
        for tk, _ in tasks:
            e = ab[f"tierA|{tk}|{vk}"]
            d = e["iface5A_delta_pp"]
            vals.append(d)
            lo.append(d - e["ci95"][0])
            hi.append(e["ci95"][1] - d)
            tops.append(e["ci95"][1])
        xi = xt + (idx - 1) * wt
        ax1.bar(xi, vals, wt * 0.88, color=col, label=vlbl, edgecolor="white", lw=0.4)
        ax1.errorbar(xi, vals, yerr=[lo, hi], fmt="none", ecolor="#334155", elinewidth=0.95, capsize=2.0)
        for x0, v, top_ci in zip(xi, vals, tops):
            ax1.text(x0, max(top_ci, 0.0) + 0.18, f"{v:+.2f}", ha="center", va="bottom",
                     fontsize=6.9, fontweight="bold" if idx == 2 else "normal",
                     color="#0B5345" if idx == 2 else "#1E293B")
    ax1.axhline(0.0, color="#334155", lw=0.9)
    ax1.set_xticks(xt)
    ax1.set_xticklabels([lb for _, lb in tasks], fontsize=8.4, fontweight="bold")
    ax1.set_ylim(-1.6, 12.2)
    ax1.set_ylabel("5Å 界面恢复率增益 Δ (pp)", fontsize=9.3, fontweight="bold", color=NAVY)
    ax1.set_title("A. 两阶段适配模块消融（互补叠加效应）", fontsize=10.2, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)

    Ts = ["0.0", "0.1", "0.2", "0.3", "0.5"]
    for side, col, s_lbl in [("protein", BLUE, "蛋白"), ("rna", TEAL, "RNA")]:
        for pre, ls, mk, m_lbl in [("prmpnn", "-", "o", "PRMPNN"), ("prior", "--", "^", "冻结先验")]:
            xs_d = [temp[f"T={T}|{side}"][f"{pre}_diversity_pct"] for T in Ts]
            ys_t8 = [temp[f"T={T}|{side}"][f"{pre}_top8_acc"] for T in Ts]
            ax2.plot(xs_d, ys_t8, ls, color=col, marker=mk, ms=5.0, lw=1.9,
                     label=f"{m_lbl} · {s_lbl} (8次采样最优)")
            if pre == "prmpnn":
                for x0, y0, T in zip(xs_d, ys_t8, Ts):
                    if T in ("0.1", "0.3"):
                        ax2.annotate(f"T={T}", (x0, y0), xytext=(3, 4),
                                     textcoords="offset points", fontsize=7.2, color=NAVY)
    ax2.set_xlabel("采样序列多样性（位点差异比例 %）", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_ylabel("8 次采样最优 5Å 界面恢复率 (%)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("B. 多温度采样：准确率–多样性权衡曲线", fontsize=10.2, fontweight="bold", color=NAVY)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    sigmas = [0.0, 0.2, 0.5, 1.0, 1.5]
    for side, ls, s_lbl in [("protein", "-", "蛋白"), ("rna", "--", "RNA")]:
        for key, col, mk, m_lbl in [
            ("prmpnn_v42", TEAL, "o", "PRMPNN"),
            ("prior", GRAY, "^", "冻结先验"),
            ("nampnn", SKY, "s", "NA-MPNN 重训"),
        ]:
            ys = [noise[f"sigma_{s}|{key}|{side}"]["iface5A_acc_macro"] for s in sigmas]
            ax3.plot(sigmas, ys, ls, color=col, marker=mk, ms=4.8, lw=1.8,
                     label=f"{m_lbl} · {s_lbl}")
    ax3.axvspan(0.0, 0.3, color="#FEF9E7", alpha=0.7, zorder=0)
    ax3.text(0.15, 68.5, "实验解析\n误差范围", ha="center", fontsize=7.4, color="#7D6608")
    ax3.set_xlabel("输入主链坐标高斯噪声标准差 σ (Å)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax3.set_ylabel("5Å 界面恢复率 (%)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax3.set_ylim(6, 75)
    ax3.set_title("C. 主链坐标噪声鲁棒性测试 (0 ~ 1.5 Å)", fontsize=10.2, fontweight="bold", color=NAVY)
    ax3.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white")
    ax3.grid(linestyle=":", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)

    _save(fig, "clean_fig07_ablation_and_robustness")


# ==============================================================================
# 图 8：可解释性实验（三）——零样本诱饵序列判别 + 中性骨架真实三维复合物修复案例
# ==============================================================================
def make_fig08_cases_and_specificity():
    spec = exp["zeroshot_specificity_discrimination"]["tierA_safe"]
    cases_all = {c["complex_id"]: c for c in exp["top_bilateral_case_studies"]}
    selected_cases = [cases_all["9CF3-ASSEMBLY1"], cases_all["5N94-ASSEMBLY1"]]

    fig = plt.figure(figsize=(13.8, 5.0))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.28, 0.94, 1.04, 0.94, 1.04],
                          left=0.05, right=0.99, top=0.86, bottom=0.14, wspace=0.18)

    ax0 = fig.add_subplot(gs[0, 0])
    decoys = [
        ("charge_swap_decoy", "正负电荷\n对调诱饵"),
        ("shuffled_composition_decoy", "同组分随机\n打乱诱饵"),
        ("partner_blind_hallucinated_decoy", "单侧盲视\n生成诱饵"),
    ]
    xd = np.arange(len(decoys))
    wd = 0.36
    for idx, (pre, mlbl, col) in enumerate([("prior", "冻结单侧先验", GRAY), ("prmpnn", "PRMPNN (中性骨架)", TEAL)]):
        vals = [spec[dk][f"{pre}_global_auroc"] for dk, _ in decoys]
        xi = xd + (idx - 0.5) * wd
        ax0.bar(xi, vals, wd * 0.88, color=col, label=mlbl, edgecolor="white")
        for x0, v, (dk, _) in zip(xi, vals, decoys):
            win = spec[dk][f"{pre}_pairwise_win_rate"]
            ax0.text(x0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold" if idx == 1 else "normal", color="#1E293B")
            if v > 22:
                ax0.text(x0, v * 0.5, f"胜{win:.0f}%", ha="center", va="center",
                         fontsize=6.6, color="white", fontweight="bold")
    ax0.axhline(50.0, color=RED, ls="--", lw=1.0)
    ax0.set_xticks(xd)
    ax0.set_xticklabels([lb for _, lb in decoys], fontsize=7.9, fontweight="bold")
    ax0.set_ylim(0, 124)
    ax0.set_ylabel("天然序列 vs 诱饵 AUROC (%)", fontsize=9.0, fontweight="bold", color=NAVY)
    ax0.set_title("A. 零样本特异性判别\n(n=65 复合物对数似然对比)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax0.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white")
    ax0.grid(axis="y", linestyle=":", alpha=0.5)
    ax0.spines[["top", "right"]].set_visible(False)

    seq_font = {"family": "monospace", "size": 6.2}
    for ci, cs in enumerate(selected_cases):
        ax3d = fig.add_subplot(gs[0, 1 + ci * 2], projection="3d")
        ca = np.asarray(cs["ca_xyz"])
        c1 = np.asarray(cs["c1_xyz"])
        pi = sorted(set(cs["p_iface_indices"]))
        ri = sorted(set(cs["r_iface_indices"]))
        ax3d.plot(ca[:, 0], ca[:, 1], ca[:, 2], color="#94A3B8", lw=1.1, alpha=0.85)
        ax3d.plot(c1[:, 0], c1[:, 1], c1[:, 2], color=AMBER, lw=1.8, alpha=0.95)
        if pi:
            ax3d.scatter(ca[pi, 0], ca[pi, 1], ca[pi, 2], color=BLUE, s=11, label="蛋白界面残基")
        if ri:
            ax3d.scatter(c1[ri, 0], c1[ri, 1], c1[ri, 2], color=RED, s=14, label="RNA 界面核苷酸")
        ax3d.set_title(
            f"{'B' if ci == 0 else 'C'}. {cs['complex_id']}\n蛋白 {cs['tierA_p_delta_pp']:+.1f} pp | RNA {cs['tierA_r_delta_pp']:+.1f} pp",
            fontsize=9.3, fontweight="bold", color=NAVY)
        ax3d.legend(loc="upper left", fontsize=6.8, frameon=False)
        ax3d.set_xticks([]); ax3d.set_yticks([]); ax3d.set_zticks([])
        for pane in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            pane.pane.set_alpha(0.0)
        ax3d.grid(False)

        axs = fig.add_subplot(gs[0, 2 + ci * 2])
        axs.axis("off")
        y = 0.96
        axs.text(0.0, y, f"蛋白界面位点（{len(cs['p_native'])} 残基）",
                 fontsize=8.3, fontweight="bold", color=NAVY, transform=axs.transAxes)
        for lbl, seq, col in [
            ("真实序列", cs["p_native"], "#111827"),
            ("冻结先验", cs["p_prior"], RED),
            ("NA-MPNN", cs["p_nampnn"], SKY),
            ("PRMPNN", cs["p_v42_tierA"], TEAL),
        ]:
            y -= 0.105
            axs.text(0.0, y, lbl, fontsize=7.4, fontweight="bold", color=col, transform=axs.transAxes)
            axs.text(0.27, y, seq, color=col, fontweight="bold" if lbl == "PRMPNN" else "normal",
                     transform=axs.transAxes, **seq_font)

        y -= 0.14
        axs.text(0.0, y, f"RNA 界面位点（{len(cs['r_native'])} 核苷酸）",
                 fontsize=8.3, fontweight="bold", color=NAVY, transform=axs.transAxes)
        for lbl, seq, col in [
            ("真实序列", cs["r_native"], "#111827"),
            ("冻结先验", cs["r_prior"], RED),
            ("NA-MPNN", cs["r_nampnn"], SKY),
            ("PRMPNN", cs["r_v42_tierA"], TEAL),
        ]:
            y -= 0.105
            axs.text(0.0, y, lbl, fontsize=7.4, fontweight="bold", color=col, transform=axs.transAxes)
            axs.text(0.27, y, seq, color=col, fontweight="bold" if lbl == "PRMPNN" else "normal",
                     transform=axs.transAxes, **seq_font)

    _save(fig, "clean_fig08_cases_and_specificity")


if __name__ == "__main__":
    make_fig01_motivation()
    make_fig02_pipeline()
    make_fig03_geometry_physics()
    make_fig04_main_results()
    make_fig05_baselines_and_clusters()
    make_fig06_charge_and_rna_zones()
    make_fig07_ablation_and_robustness()
    make_fig08_cases_and_specificity()
    print("ALL CLEAN FIGURES GENERATED")
