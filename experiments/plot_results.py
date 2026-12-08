"""Построение графиков для записки из CSV в results/ (участник 3).

Читает CSV, который пишет run_batch.py, и сохраняет в results/plots/:
    summary.csv               — среднее, стандартное отклонение и 95 % доверительный интервал
                                по каждому конфигу;
    <серия>_t95.png, _t100.png — время эвакуации от числа агентов, по механизмам (среднее +- std);
    <серия>_exits.png         — сколько людей ушло через каждый выход (200 агентов);
    <серия>_messages.png      — число сообщений информаторов от числа агентов;
    <серия>_evacuated.png     — доля вышедших, если в серии вышли не все;
    coord_t95.png             — время эвакуации от числа информаторов и доли проводников;
    <серия>_<метрика>.png     — для серий 4-й недели (knowledge, premove, contagion, rumors,
                                trust, groups, fire): столбцы по вариантам серии и механизмам;
    heatmap_<конфиг>.png      — тепловая карта: где люди стояли дольше всего.

Пример:
    python experiments/plot_results.py --csv results/runs.csv
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без окна: только сохраняем картинки

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evacuation.config import load_config
from evacuation.floorplan import load_map
from evacuation.model import resolve_path

METRICS = [
    "t100", "t95", "mean_exit_time", "exit_cv", "messages", "radio", "max_density",
    "evacuated_share", "mean_start_time", "max_panic_share", "rumors_sent", "lies_sent",
    "victims", "mean_smoke_dose", "informers_evacuated", "informers_victims",
    "informers_exit_time",
]
# цвет закреплён за механизмом, а не за порядком линий на графике
COLORS = {"baseline": "#257de0", "informers": "#f47230", "guides": "#00b894"}
NAMES = {"baseline": "без координации", "informers": "информаторы", "guides": "проводники"}
TITLES = {
    "scale": "все выходы открыты", "blocked": "главный выход закрыт",
    "knowledge": "доля знающих все выходы, B закрыт", "premove": "время реакции",
    "contagion": "заразная паника", "rumors": "слухи и ложь, B закрыт",
    "trust": "доверие слухам и скептики, B закрыт", "groups": "группы",
    "fire": "место очага пожара",
}
# какие метрики рисовать для серий 4-й недели: (колонка, подпись оси)
VARIANT_PLOTS = {
    "knowledge": [("t95", "T95, с")],
    "premove": [("t95", "T95, с"), ("mean_start_time", "Среднее время реакции, с")],
    "contagion": [("t95", "T95, с"), ("max_panic_share", "Наибольшая доля паникующих")],
    "rumors": [("t95", "T95, с"), ("rumors_sent", "Пересказов слухов"),
               ("lies_sent", "Ложных сообщений")],
    "trust": [("t95", "T95, с"), ("lies_sent", "Ложных сообщений")],
    "groups": [("t95", "T95, с")],
    "fire": [("evacuated_share", "Вышло, %"), ("victims", "Жертв")],
}
# расшифровка частей имени варианта: k030 -> «знают все: 30 %»
VARIANT_WORDS = {
    "k": "знают все {} %", "c": "заражение {}", "p": "паникёров {} %", "g": "в группах {} %",
    "w": "ждут {} с", "tr": "доверие слухам {}", "sk": "скептиков {} %",
}
VARIANT_NAMES = {
    "off": "выкл.", "on": "вкл.", "ex": "преувеличение", "deny": "отрицание",
    "both": "оба вида лжи", "a": "у A", "b": "у B", "mid": "посреди коридора",
}
# доли в долях единицы, а не в процентах
FRACTION_TOKENS = ("c", "tr")
TEXT = "#191919"
GRID = "#e5e5e5"


def style(ax, title, xlabel, ylabel):
    """Оформить оси: подписи, светлая сетка, без лишних рамок."""
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def summarize(df):
    """Среднее, std, число прогонов и полуширина 95 % доверительного интервала по конфигам."""
    keys = ["series", "config", "mechanism", "n_agents", "blocked"]
    df = df.assign(blocked=df["blocked"].fillna(""))
    metrics = [m for m in METRICS if m in df]   # в старых CSV новых колонок нет
    grouped = df.groupby(keys, dropna=False)[metrics]
    table = grouped.agg(["mean", "std", "count"])
    for metric in metrics:
        # нормальное приближение: 1,96 * std / sqrt(n)
        n = table[(metric, "count")]
        table[(metric, "ci95")] = 1.96 * table[(metric, "std")] / np.sqrt(n)
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    return table.reset_index()


def plot_vs_agents(df, series, metric, ylabel, out):
    """Линии «метрика от числа агентов» по механизмам, усы — стандартное отклонение."""
    data = df[df["series"] == series]
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for mech, group in data.groupby("mechanism"):
        stats = group.groupby("n_agents")[metric].agg(["mean", "std"]).reset_index()
        ax.errorbar(stats["n_agents"], stats["mean"], yerr=stats["std"],
                    label=NAMES.get(mech, mech), color=COLORS.get(mech), linewidth=2,
                    marker="o", markersize=7, capsize=4)
    style(ax, f"{ylabel}: {TITLES.get(series, series)}", "Число агентов", ylabel)
    ax.set_xticks(sorted(data["n_agents"].unique()))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_exits(df, series, out, n_agents=200):
    """Столбцы: сколько людей в среднем вышло через каждый выход, по механизмам."""
    data = df[(df["series"] == series) & (df["n_agents"] == n_agents)]
    exit_cols = [c for c in df.columns if c.startswith("exit_") and c != "exit_cv"]
    if data.empty or not exit_cols:
        return
    means = data.groupby("mechanism")[exit_cols].mean()
    mechs = [m for m in COLORS if m in means.index]
    x = np.arange(len(exit_cols))
    width = 0.8 / len(mechs)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, mech in enumerate(mechs):
        ax.bar(x + i * width, means.loc[mech, exit_cols], width * 0.92,
               color=COLORS[mech], label=NAMES[mech])
    ax.set_xticks(x + width * (len(mechs) - 1) / 2, [c.removeprefix("exit_") for c in exit_cols])
    style(ax, f"Загрузка выходов, {n_agents} агентов: {TITLES.get(series, series)}",
          "Выход", "Вышло человек (среднее)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_coord(df, out):
    """Время эвакуации от числа информаторов и от доли проводников (два графика рядом)."""
    data = df[df["series"] == "coord"]
    if data.empty:
        return
    # параметр — последнее число в имени конфига: coord_informers_4 -> 4
    data = data.assign(param=data["config"].str.rsplit("_", n=1).str[-1].astype(float))
    mechs = [m for m in ("informers", "guides") if m in set(data["mechanism"])]
    fig, axes = plt.subplots(1, len(mechs), figsize=(5 * len(mechs), 4), squeeze=False)
    xlabels = {"informers": "Число информаторов", "guides": "Доля проводников, %"}
    for ax, mech in zip(axes[0], mechs):
        stats = data[data["mechanism"] == mech].groupby("param")["t95"].agg(["mean", "std"])
        ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], color=COLORS[mech],
                    linewidth=2, marker="o", markersize=7, capsize=4)
        ax.set_xticks(stats.index)
        style(ax, f"{NAMES[mech].capitalize()}, главный выход закрыт", xlabels[mech], "T95, с")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def variant_of(config, mechanism):
    """Вариант серии из имени конфига: rumors_informers_p010_ex -> p010_ex."""
    parts = config.split("_")
    rest = parts[1:]
    if rest and rest[0] == mechanism:
        rest = rest[1:]
    return "_".join(rest)


def variant_label(variant):
    """Подпись варианта по-русски: p010_ex -> «паникёров 10 %, преувеличение»."""
    words = []
    for token in variant.split("_"):
        if token in VARIANT_NAMES:
            words.append(VARIANT_NAMES[token])
            continue
        prefix = token.rstrip("0123456789")
        number = token[len(prefix):]
        if prefix in VARIANT_WORDS and number:
            value = int(number)
            text = f"{value / 100:g}" if prefix in FRACTION_TOKENS else str(value)
            words.append(VARIANT_WORDS[prefix].format(text))
        elif token.isdigit():
            words.append(f"{token} чел.")
        else:
            words.append(token)
    return ", ".join(words)


def plot_variants(df, series, metric, ylabel, out):
    """Столбцы: метрика по вариантам серии, по механизмам, усы — стандартное отклонение.

    Варианты идут в том порядке, в каком их прогнал run_batch.py (по алфавиту имён).
    """
    data = df[df["series"] == series]
    if data.empty or metric not in data or data[metric].isna().all():
        return
    data = data.assign(variant=[variant_of(c, m) for c, m in
                                zip(data["config"], data["mechanism"])])
    variants = list(dict.fromkeys(data["variant"]))
    mechs = [m for m in COLORS if m in set(data["mechanism"])]
    width = 0.8 / len(mechs)
    x = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(variants) + 2), 4.5))
    for i, mech in enumerate(mechs):
        stats = (data[data["mechanism"] == mech].groupby("variant")[metric]
                 .agg(["mean", "std"]).reindex(variants))
        ax.bar(x + i * width, stats["mean"], width * 0.92, yerr=stats["std"].fillna(0),
               color=COLORS[mech], label=NAMES[mech], capsize=3)
    ax.set_xticks(x + width * (len(mechs) - 1) / 2, [variant_label(v) for v in variants],
                  rotation=30 if len(variants) > 4 else 0, ha="right" if len(variants) > 4
                  else "center")
    style(ax, f"{ylabel}: {TITLES.get(series, series)}", "", ylabel)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def find_config(stem, configs_dir):
    """Найти файл конфига по имени (без .yaml) в папке configs и её подпапках."""
    matches = sorted(Path(configs_dir).rglob(f"{stem}.yaml"))
    return matches[0] if matches else None


def plot_heatmap(path, configs_dir, out):
    """Тепловая карта из results/heatmaps/<конфиг>.npy, стены — тёмно-серым."""
    heat = np.load(path)
    config_path = find_config(path.stem, configs_dir)
    fig_w = min(14, max(5, heat.shape[1] / 18))
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * heat.shape[0] / heat.shape[1] + 1))
    shown = np.ma.masked_where(heat <= 0, heat)
    image = ax.imshow(shown, cmap="Blues", interpolation="nearest")
    if config_path is not None:
        grid, _ = load_map(resolve_path(load_config(config_path)["map"]))
        if grid.shape == heat.shape:
            walls = np.ma.masked_where(grid == 0, grid)
            ax.imshow(walls, cmap="Greys", vmin=0, vmax=1.2, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Сколько шагов в клетке стоял человек: {path.stem}", color=TEXT,
                 fontsize=11, loc="left")
    fig.colorbar(image, ax=ax, label="шагов за прогон (среднее)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Прочитать CSV и сохранить графики в results/."""
    parser = argparse.ArgumentParser(description="Графики по результатам прогонов")
    parser.add_argument("--csv", type=Path, default=Path("results/runs.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/plots"))
    parser.add_argument("--configs", type=Path, default=Path("configs"),
                        help="где искать конфиги для тепловых карт")
    args = parser.parse_args(argv)

    if not args.csv.exists():
        raise SystemExit(f"Нет файла {args.csv}, сначала запустите run_batch.py")
    df = pd.read_csv(args.csv)
    df["evacuated_share"] = 100 * df["evacuated"] / df["n_agents"]
    args.out.mkdir(parents=True, exist_ok=True)

    summarize(df).to_csv(args.out / "summary.csv", index=False)
    # графики «от числа агентов» — только для серий, где число агентов меняется
    varying = df.groupby("series")["n_agents"].nunique()
    for series in sorted(set(varying[varying > 1].index) - set(VARIANT_PLOTS)):
        plot_vs_agents(df, series, "t95", "T95, с", args.out / f"{series}_t95.png")
        plot_vs_agents(df, series, "t100", "T100, с", args.out / f"{series}_t100.png")
        plot_exits(df, series, args.out / f"{series}_exits.png")
        # если в каких-то прогонах вышли не все, T95 и T100 там не определены:
        # тогда отдельно показываем, какая доля людей вообще вышла
        if (df.loc[df["series"] == series, "evacuated_share"] < 100).any():
            plot_vs_agents(df, series, "evacuated_share", "Вышло, %",
                           args.out / f"{series}_evacuated.png")
        if (df.loc[df["series"] == series, "messages"] > 0).any():
            plot_vs_agents(df[df["mechanism"] == "informers"], series, "messages",
                           "Сообщений", args.out / f"{series}_messages.png")
    plot_coord(df, args.out / "coord_t95.png")
    for series, plots in VARIANT_PLOTS.items():
        for metric, ylabel in plots:
            plot_variants(df, series, metric, ylabel, args.out / f"{series}_{metric}.png")

    for path in sorted((args.csv.parent / "heatmaps").glob("*.npy")):
        plot_heatmap(path, args.configs, args.out / f"heatmap_{path.stem}.png")
    print(f"Графики и summary.csv сохранены в {args.out}")


if __name__ == "__main__":
    main()
