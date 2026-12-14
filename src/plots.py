"""Иллюстрации для отчёта. Анализ признаков выполнен на обучении."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import LABELS, RATES, UNITS
from src.train import RESULTS

FIG = RESULTS / "figures"
COLORS = ["#245678", "#007D79", "#B95E32"]


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / f"{name}.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def make_plots(signals, profile, x, metrics):
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    partition = pd.read_csv(RESULTS / "split.csv", index_col="cycle")
    train = x.loc[partition.partition == "train"]
    y = profile.loc[train.index, "leak"]
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = profile.leak.value_counts().reindex(LABELS)
    bars = ax.bar(list(LABELS.values()), counts, color=COLORS)
    ax.bar_label(bars, padding=4)
    ax.set(title="Степени утечки во всех циклах UCI", ylabel="Количество циклов",
           xlabel="Метка стенда", ylim=(0, 1.15 * counts.max()))
    save(fig, "classes")

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for ax, (sensor, rate) in zip(axes, RATES.items()):
        for c, color in zip(LABELS, COLORS):
            cycle = y[y == c].index[0]
            series = signals[sensor][cycle-1]
            ax.plot(np.arange(len(series))/rate, series, color=color, alpha=.77,
                    label=f"{LABELS[c]}, цикл {cycle}")
        ax.set_ylabel(f"{sensor}, {UNITS[sensor]}")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Время от начала цикла, с")
    fig.suptitle("Три примера сигналов из обучающей выборки")
    save(fig, "signals")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, sensor in zip(axes, RATES):
        sns.boxplot(y=train[f"{sensor}_mean"], x=y.map(LABELS), order=list(LABELS.values()),
                    color="#85C6CA", ax=ax, fliersize=2)
        ax.set(xlabel="Степень утечки", ylabel=f"{sensor}, {UNITS[sensor]}")
        ax.tick_params(axis="x", labelrotation=15)
    fig.suptitle("Распределение средних по циклу в обучающей выборке")
    save(fig, "distributions")

    cols = [f"{s}_{k}" for s in RATES for k in ("mean", "std")]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(train[cols].corr(method="spearman"), annot=True, fmt=".2f",
                vmin=-1, vmax=1, cmap="vlag", ax=ax, cbar_kws={"label":"Коэффициент Спирмена"})
    ax.set(title="Ранговая корреляция измерений на обучении",
           xlabel="Признак", ylabel="Признак")
    ax.tick_params(axis="x", labelrotation=32)
    ax.tick_params(axis="y", labelrotation=0)
    save(fig, "correlation")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (metric, label) in enumerate([("accuracy", "Accuracy"), ("f1_macro", "F1 macro")]):
        bars = ax.bar(np.arange(3)+(i-.5)*.33, metrics[metric], width=.30,
                      color=COLORS[i], label=label)
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xticks(range(3), ["Частый класс", "Дерево", "Случайный лес"])
    ax.set(title="Качество на отложенных режимах стенда", xlabel="Модель",
           ylabel="Значение метрики", ylim=(0, 1.15))
    ax.legend(loc="upper left", ncol=2)
    save(fig, "models")

    matrix = pd.read_csv(RESULTS / "confusion_Forest.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=LABELS.values(),
                yticklabels=LABELS.values(), cbar_kws={"label": "Число циклов"})
    ax.tick_params(axis="y", labelrotation=0)
    ax.set(title="Ошибки случайного леса", xlabel="Прогноз", ylabel="Метка стенда")
    save(fig, "confusion")

    values = pd.read_csv(RESULTS / "importance.csv", index_col=0).importance.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.barh(values.index, values, color=COLORS[1])
    ax.set(title="Наиболее важные признаки случайного леса",
           xlabel="Доля снижения неоднородности", ylabel="Признак")
    save(fig, "importance")
