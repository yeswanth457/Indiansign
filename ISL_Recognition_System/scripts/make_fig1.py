import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output", "figures", "fig1_workflow.png",
)
plt.rcParams["font.family"] = "Times New Roman"


def draw_box(ax, x, y, w, h, title, subtitle, fc="#ffffff", ec="#065f46", lw=1.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0f172a", zorder=4)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.8, color="#334155", zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#065f46"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4",
        color=color, linewidth=1.8, zorder=5,
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=600)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage 1 container
    s1 = FancyBboxPatch((0.02, 0.54), 0.96, 0.39, boxstyle="round,pad=0.01,rounding_size=0.03",
                        facecolor="#f8fafc", edgecolor="#334155", linewidth=1.4, linestyle="-", zorder=1)
    ax.add_patch(s1)
    ax.text(0.5, 0.895, "Stage 1: Webcam Capture, MediaPipe Landmark Extraction & Feature Pipeline",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#0f172a", zorder=2)

    # Stage 2 container
    s2 = FancyBboxPatch((0.02, 0.05), 0.96, 0.39, boxstyle="round,pad=0.01,rounding_size=0.03",
                        facecolor="#f0fdf4", edgecolor="#065f46", linewidth=1.4, linestyle="-", zorder=1)
    ax.add_patch(s2)
    ax.text(0.5, 0.405, "Stage 2: Hybrid Ensemble Inference, Decision Gate & Bilingual Translation",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#064e3b", zorder=2)

    bw, bh = 0.27, 0.21
    xs = [0.055, 0.365, 0.675]

    # Row 1 boxes
    draw_box(ax, xs[0], 0.59, bw, bh, "Live Webcam / Kaggle ISL", "320×240 stream or 1,427 clips", ec="#334155")
    draw_box(ax, xs[1], 0.59, bw, bh, "MediaPipe Hand Landmarker", "21×3 keypoints per hand (L/R)", ec="#334155")
    draw_box(ax, xs[2], 0.59, bw, bh, "266-D Feature Vector", "Norm + 6D token + masks (T=30)", ec="#334155")
    draw_arrow(ax, xs[0] + bw + 0.005, 0.695, xs[1] - 0.005, 0.695, color="#334155")
    draw_arrow(ax, xs[1] + bw + 0.005, 0.695, xs[2] - 0.005, 0.695, color="#334155")

    # Connector from Stage 1 to Stage 2
    ax.plot([xs[2] + bw / 2, xs[2] + bw / 2, xs[0] + bw / 2], [0.585, 0.49, 0.49], color="#065f46", lw=1.8, zorder=4)
    draw_arrow(ax, xs[0] + bw / 2, 0.49, xs[0] + bw / 2, 0.325, color="#065f46")

    # Row 2 boxes
    draw_box(ax, xs[0], 0.10, bw, bh, "3-Model Weighted Ensemble", "0.60 SPOTER + 0.30 MLP + 0.10 CNN-GRU", ec="#065f46")
    draw_box(ax, xs[1], 0.10, bw, bh, "Early Decision Gate", "5-frame avg, conf ≥ 0.55, 1.2s cooldown", ec="#065f46")
    draw_box(ax, xs[2], 0.10, bw, bh, "English / Tamil Output", "Redis cache, Custom Signs & TTS", fc="#ecfdf5", ec="#064e3b", lw=1.8)
    draw_arrow(ax, xs[0] + bw + 0.005, 0.205, xs[1] - 0.005, 0.205, color="#065f46")
    draw_arrow(ax, xs[1] + bw + 0.005, 0.205, xs[2] - 0.005, 0.205, color="#065f46")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved crisp Fig. 1 workflow diagram: {OUT_PATH}")


if __name__ == "__main__":
    main()
