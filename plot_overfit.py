"""
plot_overfit.py — Визуализация сигналов переобучения после обучения
====================================================================
Читает overfit_log.json из папки с весами и строит 3 графика:
  1. Train loss vs Val loss + Loss Gap
  2. mAP50 по эпохам с отметкой плато
  3. Сигнал Val Loss Rise

Запуск:
    python plot_overfit.py --log runs/train/drone_yolov8n_20250523_a3f2/overfit_log.json
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Загрузка лога
# ─────────────────────────────────────────────────────────────────────────────

def load_log(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Детектор сигналов (повторяет логику OverfitGuard для визуализации)
# ─────────────────────────────────────────────────────────────────────────────

def detect_signals(history: list[dict], cfg: dict) -> dict:
    """
    Возвращает dict с эпохами срабатывания каждого сигнала.
    """
    warmup = cfg.get("warmup_epochs", 10)

    gap_streak       = 0
    val_rise_streak  = 0
    best_map         = 0.0
    map_no_improve   = 0

    signals = {
        "gap_epochs":       [],   # эпохи где gap > threshold
        "plateau_start":    None, # эпоха начала плато
        "rise_epochs":      [],   # эпохи где val растёт при падающем train
        "stop_epoch":       None,
        "stop_reason":      "",
    }

    for i, rec in enumerate(history):
        epoch      = rec["epoch"]
        tl         = rec.get("train_loss") or 0
        vl         = rec.get("val_loss", 0)
        map50      = rec.get("map50", 0)

        if epoch <= warmup or tl == 0:
            continue

        # Сигнал 1
        gap = (vl - tl) / (tl + 1e-9)
        if gap > cfg.get("loss_gap_threshold", 0.25):
            gap_streak += 1
            signals["gap_epochs"].append(epoch)
        else:
            gap_streak = 0

        # Сигнал 2
        if map50 > best_map + 1e-4:
            best_map       = map50
            map_no_improve = 0
            signals["plateau_start"] = None
        else:
            map_no_improve += 1
            if signals["plateau_start"] is None:
                signals["plateau_start"] = epoch

        # Сигнал 3
        if i > 0:
            prev = history[i - 1]
            prev_tl = prev.get("train_loss") or 0
            prev_vl = prev.get("val_loss", 0)
            if vl > prev_vl + 1e-4 and tl < prev_tl - 1e-4:
                val_rise_streak += 1
                signals["rise_epochs"].append(epoch)
            else:
                val_rise_streak = 0

        # Первая остановка
        if signals["stop_epoch"] is None:
            if gap_streak >= cfg.get("loss_gap_patience", 5):
                signals["stop_epoch"]  = epoch
                signals["stop_reason"] = "Сигнал 1: Loss Gap"
            elif map_no_improve >= cfg.get("map_plateau_patience", 8):
                signals["stop_epoch"]  = epoch
                signals["stop_reason"] = "Сигнал 2: mAP Plateau"
            elif val_rise_streak >= cfg.get("val_loss_rise_patience", 5):
                signals["stop_epoch"]  = epoch
                signals["stop_reason"] = "Сигнал 3: Val Loss Rise"

    return signals


# ─────────────────────────────────────────────────────────────────────────────
# Построение графиков
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {
    "train":   "#4C9BE8",
    "val":     "#E8664C",
    "map":     "#4CE87A",
    "gap":     "#FFD700",
    "rise":    "#FF6BFF",
    "stop":    "#FF3333",
    "plateau": "#FFA500",
    "bg":      "#1a1a2e",
    "grid":    "#2a2a4a",
    "text":    "#e0e0f0",
}

OVERFIT_CFG = {
    "loss_gap_threshold":    0.25,
    "loss_gap_patience":     5,
    "map_plateau_patience":  8,
    "val_loss_rise_patience": 5,
    "warmup_epochs":         10,
}


def plot(log_path: str, out_path: str | None = None):
    history = load_log(log_path)
    signals = detect_signals(history, OVERFIT_CFG)

    epochs     = [r["epoch"]      for r in history]
    train_loss = [r.get("train_loss") or 0 for r in history]
    val_loss   = [r.get("val_loss", 0)     for r in history]
    map50      = [r.get("map50", 0)        for r in history]
    gap        = [(v - t) / (t + 1e-9) * 100
                  for t, v in zip(train_loss, val_loss)]

    fig, axes = plt.subplots(3, 1, figsize=(13, 12),
                             facecolor=COLORS["bg"])
    fig.suptitle("Мониторинг переобучения — OverfitGuard",
                 color=COLORS["text"], fontsize=15, fontweight="bold", y=0.98)

    for ax in axes:
        ax.set_facecolor(COLORS["bg"])
        ax.tick_params(colors=COLORS["text"])
        ax.spines[:].set_color(COLORS["grid"])
        ax.grid(color=COLORS["grid"], linewidth=0.7, linestyle="--", alpha=0.6)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_color(COLORS["text"])

    warmup = OVERFIT_CFG["warmup_epochs"]

    # ── График 1: Train / Val Loss + Gap ─────────────────────────────────────
    ax1 = axes[0]
    ax1.set_title("Сигнал 1 — Loss Gap (val_loss vs train_loss)",
                  color=COLORS["text"], fontsize=11)
    ax1.plot(epochs, train_loss, color=COLORS["train"], lw=2, label="Train Loss")
    ax1.plot(epochs, val_loss,   color=COLORS["val"],   lw=2, label="Val Loss",
             linestyle="--")

    # Закрашиваем зону Gap когда он > threshold
    ax1_r = ax1.twinx()
    ax1_r.set_facecolor(COLORS["bg"])
    ax1_r.tick_params(colors=COLORS["text"])
    ax1_r.spines[:].set_color(COLORS["grid"])
    for label in ax1_r.get_yticklabels():
        label.set_color(COLORS["text"])
    ax1_r.plot(epochs, gap, color=COLORS["gap"], lw=1.2, alpha=0.7,
               label="Gap %")
    threshold_pct = OVERFIT_CFG["loss_gap_threshold"] * 100
    ax1_r.axhline(threshold_pct, color=COLORS["gap"], lw=1,
                  linestyle=":", alpha=0.6, label=f"Порог {threshold_pct:.0f}%")
    ax1_r.fill_between(epochs, gap, threshold_pct,
                       where=[g > threshold_pct for g in gap],
                       color=COLORS["gap"], alpha=0.15)
    ax1_r.set_ylabel("Gap %", color=COLORS["text"])

    # Warmup зона
    ax1.axvspan(0, warmup, color="#ffffff", alpha=0.03, label="Прогрев")
    ax1.axvline(warmup, color="#ffffff", lw=0.8, linestyle=":", alpha=0.4)

    # Отметка остановки
    if signals["stop_epoch"] and "Сигнал 1" in signals["stop_reason"]:
        ax1.axvline(signals["stop_epoch"], color=COLORS["stop"],
                    lw=2, linestyle="-", label=f"Стоп э.{signals['stop_epoch']}")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               facecolor=COLORS["bg"], edgecolor=COLORS["grid"],
               labelcolor=COLORS["text"], fontsize=8, loc="upper left")
    ax1.set_ylabel("Loss", color=COLORS["text"])
    ax1.set_xlim(left=1)

    # ── График 2: mAP50 + Plateau ─────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_title("Сигнал 2 — mAP50 Plateau", color=COLORS["text"], fontsize=11)
    ax2.plot(epochs, map50, color=COLORS["map"], lw=2, label="mAP50")

    best_idx  = int(np.argmax(map50))
    best_ep   = epochs[best_idx]
    best_val  = map50[best_idx]
    ax2.scatter([best_ep], [best_val], color=COLORS["map"], s=80, zorder=5)
    ax2.annotate(f"  best={best_val:.4f} @ э.{best_ep}",
                 xy=(best_ep, best_val), color=COLORS["map"], fontsize=8)

    # Зона плато
    if signals["plateau_start"]:
        ax2.axvspan(signals["plateau_start"], max(epochs),
                    color=COLORS["plateau"], alpha=0.08, label="Плато")
        ax2.axvline(signals["plateau_start"], color=COLORS["plateau"],
                    lw=1.5, linestyle="--",
                    label=f"Плато с э.{signals['plateau_start']}")

    if signals["stop_epoch"] and "Сигнал 2" in signals["stop_reason"]:
        ax2.axvline(signals["stop_epoch"], color=COLORS["stop"],
                    lw=2, linestyle="-", label=f"Стоп э.{signals['stop_epoch']}")

    ax2.axvspan(0, warmup, color="#ffffff", alpha=0.03)
    ax2.axvline(warmup, color="#ffffff", lw=0.8, linestyle=":", alpha=0.4)
    ax2.set_ylabel("mAP50", color=COLORS["text"])
    ax2.set_xlim(left=1)
    ax2.legend(facecolor=COLORS["bg"], edgecolor=COLORS["grid"],
               labelcolor=COLORS["text"], fontsize=8)

    # ── График 3: Val Loss Rise ───────────────────────────────────────────────
    ax3 = axes[2]
    ax3.set_title("Сигнал 3 — Val Loss Rise (при падающем Train Loss)",
                  color=COLORS["text"], fontsize=11)
    ax3.plot(epochs, train_loss, color=COLORS["train"], lw=2, label="Train Loss")
    ax3.plot(epochs, val_loss,   color=COLORS["val"],   lw=2, label="Val Loss",
             linestyle="--")

    # Подсвечиваем эпохи где сработал Сигнал 3
    if signals["rise_epochs"]:
        rise_y = [val_loss[epochs.index(e)] for e in signals["rise_epochs"]
                  if e in epochs]
        ax3.scatter(signals["rise_epochs"][:len(rise_y)], rise_y,
                    color=COLORS["rise"], s=40, zorder=5, alpha=0.8,
                    label="Val↑ при Train↓")

    if signals["stop_epoch"] and "Сигнал 3" in signals["stop_reason"]:
        ax3.axvline(signals["stop_epoch"], color=COLORS["stop"],
                    lw=2, linestyle="-", label=f"Стоп э.{signals['stop_epoch']}")

    ax3.axvspan(0, warmup, color="#ffffff", alpha=0.03, label="Прогрев")
    ax3.axvline(warmup, color="#ffffff", lw=0.8, linestyle=":", alpha=0.4)
    ax3.set_ylabel("Loss", color=COLORS["text"])
    ax3.set_xlabel("Эпоха", color=COLORS["text"])
    ax3.set_xlim(left=1)
    ax3.legend(facecolor=COLORS["bg"], edgecolor=COLORS["grid"],
               labelcolor=COLORS["text"], fontsize=8)

    # ── Итоговый баннер остановки ─────────────────────────────────────────────
    if signals["stop_epoch"]:
        fig.text(0.5, 0.005,
                 f"🛑  Обучение остановлено на эпохе {signals['stop_epoch']}  "
                 f"·  {signals['stop_reason']}",
                 ha="center", color=COLORS["stop"], fontsize=10,
                 fontweight="bold")

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])

    save_to = out_path or str(Path(log_path).parent / "overfit_report.png")
    plt.savefig(save_to, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"])
    print(f"[✓] График сохранён: {save_to}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def plot_score(signals_log_path: str, out_path: str | None = None):
    """Строит график Composite Score из SmartOverfitGuard."""
    with open(signals_log_path) as f:
        data = json.load(f)

    if not data:
        print("Нет данных в signals_log.json")
        return

    epochs        = [d["epoch"]         for d in data]
    scores        = [d["score"]         for d in data]
    sig_trend_vl  = [d["sig_trend_vl"]  for d in data]
    sig_trend_map = [d["sig_trend_map"] for d in data]
    sig_mk        = [d["sig_mk_vl"]     for d in data]
    sig_gap       = [d["sig_gap"]       for d in data]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8),
                                    facecolor=COLORS["bg"])
    fig.suptitle("SmartOverfitGuard — Composite Score",
                 color=COLORS["text"], fontsize=14, fontweight="bold")

    for ax in (ax1, ax2):
        ax.set_facecolor(COLORS["bg"])
        ax.tick_params(colors=COLORS["text"])
        ax.spines[:].set_color(COLORS["grid"])
        ax.grid(color=COLORS["grid"], linewidth=0.7, linestyle="--", alpha=0.5)

    # График 1: Composite Score
    ax1.set_title("Composite Score (0=норма, 1=переобучение)", color=COLORS["text"])
    ax1.fill_between(epochs, scores, alpha=0.3, color="#E8664C")
    ax1.plot(epochs, scores, color="#E8664C", lw=2, label="Score")
    threshold = 0.65
    ax1.axhline(threshold, color=COLORS["stop"], lw=1.5, linestyle="--",
                label=f"Порог {threshold}")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score", color=COLORS["text"])
    ax1.legend(facecolor=COLORS["bg"], labelcolor=COLORS["text"],
               edgecolor=COLORS["grid"], fontsize=9)

    # График 2: Компоненты score
    ax2.set_title("Компоненты Score", color=COLORS["text"])
    ax2.plot(epochs, sig_trend_vl,  color="#4C9BE8", lw=1.5, label="trend val_loss")
    ax2.plot(epochs, sig_trend_map, color="#4CE87A", lw=1.5, label="trend mAP↓")
    ax2.plot(epochs, sig_mk,        color="#FFD700", lw=1.5, label="Mann-Kendall")
    ax2.plot(epochs, sig_gap,       color="#FF6BFF", lw=1.5, label="Adaptive gap")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Сигнал", color=COLORS["text"])
    ax2.set_xlabel("Эпоха",  color=COLORS["text"])
    ax2.legend(facecolor=COLORS["bg"], labelcolor=COLORS["text"],
               edgecolor=COLORS["grid"], fontsize=9)

    for ax in (ax1, ax2):
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_color(COLORS["text"])

    plt.tight_layout()
    save_to = out_path or str(Path(signals_log_path).parent / "score_report.png")
    plt.savefig(save_to, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    print(f"[✓] Score-график: {save_to}")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Визуализация переобучения")
    p.add_argument("--log",      type=str, required=True,
                   help="Путь к overfit_log.json или signals_log.json")
    p.add_argument("--out",      type=str, default=None)
    p.add_argument("--score",    action="store_true",
                   help="Строить график Composite Score (нужен signals_log.json)")
    args = p.parse_args()

    if args.score:
        plot_score(args.log, args.out)
    else:
        plot(args.log, args.out)
