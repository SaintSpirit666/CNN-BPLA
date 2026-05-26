"""
overfit_guard.py — Умный детектор переобучения
================================================
Алгоритм работает в 4 слоя:

  Слой 1 — Сглаживание (EMA)
      Убирает шум из метрик перед анализом

  Слой 2 — Трендовый анализ (линейная регрессия)
      Определяет реальный наклон val_loss / mAP50
      по скользящему окну — отличает временный всплеск
      от устойчивого ухудшения

  Слой 3 — Статистический тест (Mann-Kendall)
      Без предположений о распределении данных
      определяет монотонный тренд с уверенностью.
      Не реагирует на единичные выбросы.

  Слой 4 — Адаптивный порог + Composite Score
      Базовый разрыв loss вычисляется из периода прогрева —
      порог подстраивается под конкретную модель.
      Все сигналы взвешиваются → единый score [0..1].
      Остановка только если score > threshold несколько эпох.

Подготовка к LSTM:
      Каждая эпоха пишется в training_history.jsonl —
      нормализованные признаки готовы для обучения
      метаклассификатора когда накопится достаточно данных.
"""

from __future__ import annotations
import json
import math
from collections import deque
from pathlib import Path


# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

GUARD_CONFIG = {
    # Прогрев — не принимаем решений первые N эпох
    "warmup_epochs":       20,

    # EMA сглаживание (0 = нет, 0.3 = сильное)
    "ema_alpha":           0.3,

    # Окно для линейной регрессии (эпох)
    "trend_window":        8,

    # Mann-Kendall: минимальное окно и порог tau
    "mk_window":           10,
    "mk_tau_threshold":    0.6,    # 1.0 = строго монотонно

    # Adaptive gap: во сколько раз текущий gap > базового → сигнал
    "gap_multiplier":      2.5,

    # Composite score: порог и patience
    "score_threshold":     0.65,   # [0..1] — чем выше, тем строже
    "score_patience":      5,      # эпох подряд выше порога → стоп

    # Веса сигналов в composite score
    "weights": {
        "trend_val_loss":  0.30,   # наклон val_loss вверх
        "trend_map":       0.30,   # наклон mAP вниз
        "mk_val_loss":     0.25,   # Mann-Kendall для val_loss
        "adaptive_gap":    0.15,   # превышение адаптивного порога
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ══════════════════════════════════════════════════════════════════════════════

def ema(series: list[float], alpha: float) -> list[float]:
    """Экспоненциальное скользящее среднее."""
    if not series:
        return []
    result = [series[0]]
    for v in series[1:]:
        result.append(alpha * v + (1 - alpha) * result[-1])
    return result


def linear_slope(values: list[float]) -> float:
    """
    Нормализованный наклон линейной регрессии.
    > 0 → растёт, < 0 → падает.
    Возвращает наклон делённый на среднее (относительный).
    """
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(values) / n
    num   = sum((x - mx) * (y - my) for x, y in zip(xs, values))
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0 or my == 0:
        return 0.0
    return (num / denom) / (abs(my) + 1e-9)


def mann_kendall_tau(values: list[float]) -> float:
    """
    Tau-статистика теста Манна-Кендалла [-1..+1].
    +1 = строго возрастающий тренд
    -1 = строго убывающий тренд
     0 = нет тренда

    Не требует нормального распределения, устойчив к выбросам.
    """
    n = len(values)
    if n < 3:
        return 0.0
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = values[j] - values[i]
            if diff > 0:
                s += 1
            elif diff < 0:
                s -= 1
    pairs = n * (n - 1) / 2
    return s / pairs


def sigmoid(x: float) -> float:
    """Sigmoid для перевода любого числа в [0..1]."""
    return 1.0 / (1.0 + math.exp(-x))


# ══════════════════════════════════════════════════════════════════════════════
# ОСНОВНОЙ ДЕТЕКТОР
# ══════════════════════════════════════════════════════════════════════════════

class SmartOverfitGuard:
    """
    Многослойный детектор переобучения.
    Подключается как Ultralytics callback.
    """

    def __init__(self, cfg: dict = None, save_dir: str | Path = None):
        self.cfg      = cfg or GUARD_CONFIG
        self.save_dir = Path(save_dir) if save_dir else None

        # История метрик
        self.history: list[dict] = []

        # EMA-сглаженные ряды
        self._ema_vl:  list[float] = []
        self._ema_tl:  list[float] = []
        self._ema_map: list[float] = []

        # Adaptive gap baseline (вычисляется из warmup)
        self._baseline_gap: float | None = None

        # Composite score streak
        self._score_streak = 0

        # Результат
        self.stopped = False
        self.reason  = ""
        self.signals_log: list[dict] = []  # для визуализации

    # ── Callback Ultralytics ───────────────────────────────────────────────
    def on_fit_epoch_end(self, trainer):
        epoch = trainer.epoch + 1
        m     = trainer.metrics

        tl    = float(trainer.tloss.mean()) if hasattr(trainer, "tloss") else 0.0
        vl    = float(m.get("val/box_loss", 0) +
                      m.get("val/cls_loss", 0) +
                      m.get("val/dfl_loss", 0))
        map50 = float(m.get("metrics/mAP50(B)", 0))

        # Записываем сырые данные
        rec = {"epoch": epoch, "train_loss": tl, "val_loss": vl, "map50": map50}
        self.history.append(rec)

        # Обновляем EMA
        alpha = self.cfg["ema_alpha"]
        self._ema_tl  = ema([r["train_loss"] for r in self.history], alpha)
        self._ema_vl  = ema([r["val_loss"]   for r in self.history], alpha)
        self._ema_map = ema([r["map50"]       for r in self.history], alpha)

        # Сохраняем лог
        self._flush_logs(trainer)

        warmup = self.cfg["warmup_epochs"]

        # ── Вычисляем baseline gap после прогрева ─────────────────────────
        if epoch == warmup and self._baseline_gap is None:
            warmup_gaps = [
                (self._ema_vl[i] - self._ema_tl[i]) / (self._ema_tl[i] + 1e-9)
                for i in range(len(self._ema_tl))
                if self._ema_tl[i] > 0
            ]
            if warmup_gaps:
                self._baseline_gap = sum(warmup_gaps) / len(warmup_gaps)
                print(f"\n[OverfitGuard] Baseline gap установлен: "
                      f"{self._baseline_gap*100:.1f}%  "
                      f"(адаптивный порог: "
                      f"{self._baseline_gap * self.cfg['gap_multiplier']*100:.1f}%)\n")

        if epoch <= warmup:
            return

        # ── Слой 2: Трендовый анализ ───────────────────────────────────────
        tw = self.cfg["trend_window"]
        vl_window  = self._ema_vl[-tw:]
        map_window = self._ema_map[-tw:]

        slope_vl  = linear_slope(vl_window)   # > 0 плохо (val loss растёт)
        slope_map = linear_slope(map_window)   # < 0 плохо (mAP падает)

        # Нормируем в [0..1]: чем хуже тренд, тем выше score
        sig_trend_vl  = sigmoid(slope_vl  * 20)         # растёт → к 1
        sig_trend_map = sigmoid(-slope_map * 20)         # падает → к 1

        # ── Слой 3: Mann-Kendall ───────────────────────────────────────────
        mk_w = self.cfg["mk_window"]
        mk_tau_vl = mann_kendall_tau(self._ema_vl[-mk_w:])   # +1 = плохо
        mk_tau_threshold = self.cfg["mk_tau_threshold"]

        sig_mk_vl = max(0.0, mk_tau_vl / mk_tau_threshold)   # [0..1+]
        sig_mk_vl = min(sig_mk_vl, 1.0)

        # ── Слой 4: Adaptive Gap ──────────────────────────────────────────
        if self._baseline_gap is not None and tl > 0:
            current_gap = (self._ema_vl[-1] - self._ema_tl[-1]) / (self._ema_tl[-1] + 1e-9)
            gap_ratio   = current_gap / (self._baseline_gap + 1e-9)
            sig_gap     = sigmoid((gap_ratio - self.cfg["gap_multiplier"]) * 3)
        else:
            sig_gap = 0.0

        # ── Composite Score ───────────────────────────────────────────────
        w = self.cfg["weights"]
        score = (
            w["trend_val_loss"] * sig_trend_vl  +
            w["trend_map"]      * sig_trend_map +
            w["mk_val_loss"]    * sig_mk_vl     +
            w["adaptive_gap"]   * sig_gap
        )

        # Логируем сигналы для визуализации
        self.signals_log.append({
            "epoch":         epoch,
            "score":         round(score, 4),
            "sig_trend_vl":  round(sig_trend_vl, 4),
            "sig_trend_map": round(sig_trend_map, 4),
            "sig_mk_vl":     round(sig_mk_vl, 4),
            "sig_gap":       round(sig_gap, 4),
            "slope_vl":      round(slope_vl, 6),
            "slope_map":     round(slope_map, 6),
            "mk_tau":        round(mk_tau_vl, 4),
        })

        # Прогресс каждые 5 эпох
        if epoch % 5 == 0:
            bar_len  = 20
            filled   = int(score * bar_len)
            bar      = "█" * filled + "░" * (bar_len - filled)
            status   = "⚠" if score > self.cfg["score_threshold"] else "✓"
            print(f"  [Guard э.{epoch:3d}] [{bar}] {score:.2f} {status}  "
                  f"trend_vl={sig_trend_vl:.2f} "
                  f"trend_map={sig_trend_map:.2f} "
                  f"mk={sig_mk_vl:.2f} "
                  f"gap={sig_gap:.2f}")

        # ── Решение об остановке ──────────────────────────────────────────
        if score > self.cfg["score_threshold"]:
            self._score_streak += 1
        else:
            self._score_streak = 0

        if self._score_streak >= self.cfg["score_patience"]:
            reason = (
                f"Composite score={score:.3f} > {self.cfg['score_threshold']} "
                f"в течение {self._score_streak} эпох подряд  |  "
                f"trend_vl={sig_trend_vl:.2f}  "
                f"trend_map={sig_trend_map:.2f}  "
                f"mk={sig_mk_vl:.2f}  "
                f"gap={sig_gap:.2f}"
            )
            self._stop(trainer, epoch, reason)

    def _stop(self, trainer, epoch: int, reason: str):
        if self.stopped:
            return
        self.stopped = True
        self.reason  = reason
        print(f"\n{'='*60}")
        print(f"  ⚠  ОСТАНОВКА — эпоха {epoch}")
        print(f"  {reason}")
        print(f"  Лучшие веса сохранены.")
        print(f"{'='*60}\n")
        trainer.stop = True

    def _flush_logs(self, trainer):
        """Сохраняет логи для визуализации и подготовки LSTM."""
        try:
            d = Path(trainer.save_dir)

            # Основной лог (для plot_overfit.py)
            with open(d / "overfit_log.json", "w") as f:
                json.dump(self.history, f, indent=2)

            # Лог сигналов (для визуализации score)
            if self.signals_log:
                with open(d / "signals_log.json", "w") as f:
                    json.dump(self.signals_log, f, indent=2)

            # JSONL для будущего LSTM — каждая строка = один обучающий пример
            lstm_path = d / "lstm_training_data.jsonl"
            if self.history:
                rec = self.history[-1]
                # Нормализованные признаки готовые для LSTM
                features = self._extract_features()
                line = json.dumps({
                    "epoch":    rec["epoch"],
                    "features": features,
                    "label":    int(self.stopped),  # 1 = переобучение
                }, ensure_ascii=False)
                with open(lstm_path, "a") as f:
                    f.write(line + "\n")
        except Exception:
            pass

    def _extract_features(self) -> list[float]:
        """
        12 нормализованных признаков для LSTM.
        Порядок фиксирован — не менять при сборе данных.
        """
        if len(self.history) < 2:
            return [0.0] * 12

        last = self.history[-1]
        prev = self.history[-2]

        tl    = last["train_loss"] or 1e-9
        vl    = last["val_loss"]
        map50 = last["map50"]

        # Относительные изменения
        d_tl  = (last["train_loss"] - prev["train_loss"]) / (abs(prev["train_loss"]) + 1e-9)
        d_vl  = (last["val_loss"]   - prev["val_loss"])   / (abs(prev["val_loss"])   + 1e-9)
        d_map = (last["map50"]      - prev["map50"])       / (abs(prev["map50"])      + 1e-9)

        gap   = (vl - tl) / (tl + 1e-9)

        tw = min(self.cfg["trend_window"], len(self._ema_vl))
        slope_vl  = linear_slope(self._ema_vl[-tw:])
        slope_map = linear_slope(self._ema_map[-tw:])

        mk_w   = min(self.cfg["mk_window"], len(self._ema_vl))
        mk_tau = mann_kendall_tau(self._ema_vl[-mk_w:])

        bg     = self._baseline_gap or gap
        gap_r  = gap / (bg + 1e-9)

        sig = self.signals_log[-1] if self.signals_log else {}

        return [
            round(d_tl,         6),   # 0: δ train_loss
            round(d_vl,         6),   # 1: δ val_loss
            round(d_map,        6),   # 2: δ mAP50
            round(gap,          6),   # 3: gap val-train
            round(gap_r,        6),   # 4: gap / baseline
            round(slope_vl,     6),   # 5: наклон val_loss (регрессия)
            round(slope_map,    6),   # 6: наклон mAP (регрессия)
            round(mk_tau,       6),   # 7: Mann-Kendall tau
            round(map50,        6),   # 8: текущий mAP50
            round(vl,           6),   # 9: текущий val_loss
            round(sig.get("score", 0), 6),   # 10: composite score
            round(float(self.stopped), 6),   # 11: флаг остановки
        ]

    def report(self):
        print("\n── SmartOverfitGuard ──────────────────────────────────")
        if self.stopped:
            print(f"  Остановлено: {self.reason}")
        else:
            print("  Переобучение не обнаружено ✓")
        if self.history:
            best = max(self.history, key=lambda x: x["map50"])
            print(f"  Лучшая эпоха : {best['epoch']}  mAP50={best['map50']:.4f}")
        if self._baseline_gap is not None:
            print(f"  Baseline gap : {self._baseline_gap*100:.1f}%")
        if self.signals_log:
            last = self.signals_log[-1]
            print(f"  Последний score: {last['score']:.3f}  "
                  f"(порог: {self.cfg['score_threshold']})")
        print("──────────────────────────────────────────────────────\n")
