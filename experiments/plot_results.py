"""Построение графиков и таблиц для записки из CSV в results/ (участник 3).

Читает CSV, который пишет run_batch.py, и сохраняет в results/plots/:
    summary.csv               — среднее, std, число прогонов с числом (count) и полуширина
                                95 % доверительного интервала по каждому конфигу;
    table.csv                 — таблица для записки: T95 и T100 вида «177 ± 31 с (6 из 10)»,
                                доля вышедших и жертвы;
    <серия>_<метрика>.png     — scale и blocked: метрика от числа агентов, по механизмам;
    <серия>_exits.png         — scale и blocked: сколько людей ушло через каждый выход
                                (200 агентов), усы — std;
    <серия>_messages.png      — scale и blocked: сообщения информаторов от числа агентов;
    coord_<метрика>.png       — от числа информаторов и от доли проводников;
    <серия>_<метрика>.png     — knowledge, groups, fire, lies, trust: столбцы по вариантам
                                серии и механизмам;
    heatmap_<конфиг>.png      — тепловая карта: где люди стояли дольше всего.
Метрики — T95, T100 и доля вышедших, в fire — доля вышедших и жертвы. На всех графиках усы —
стандартное отклонение. Если T95 или T100 есть не во всех прогонах (вышли не все), среднее
считается только по прогонам, где оно есть, и на графике рядом подписано, по скольким
(например, «6/10»).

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
COLORS = {"baseline": "#257de0", "informers": "#f47230", "guides": "#00b894",
          "combined": "#8e44ad"}
NAMES = {"baseline": "без координации", "informers": "информаторы", "guides": "проводники",
         "combined": "информаторы и проводники"}
TITLES = {
    "scale": "все выходы открыты", "blocked": "главный выход закрыт",
    "coord": "число координаторов, B закрыт", "knowledge": "доля знающих все выходы, B закрыт",
    "groups": "группы", "fire": "место очага пожара", "lies": "ложь паникёров, B закрыт",
    "trust": "доверие слухам и скептики, B закрыт",
}
# основные метрики: (колонка, подпись оси)
T95 = ("t95", "T95, с")
T100 = ("t100", "T100, с")
EVACUATED = ("evacuated_share", "Вышло, %")
MAIN_PLOTS = [T95, T100, EVACUATED]
# серии, где меняется число агентов
AGENT_SERIES = ("scale", "blocked")
# серии, где сравниваются варианты: какие метрики рисовать
VARIANT_PLOTS = {
    "knowledge": MAIN_PLOTS, "groups": MAIN_PLOTS, "lies": MAIN_PLOTS, "trust": MAIN_PLOTS,
    "fire": [EVACUATED, ("victims", "Жертв")],
}
# метрики, которые бывают nan (вышли не все): у них подписываем число прогонов
TIME_METRICS = ("t95", "t100")
# расшифровка частей имени варианта: k030 -> «знают все 30 %»
VARIANT_WORDS = {
    "k": "знают все {} %", "g": "в группах {} %", "p": "паникёров {} %",
    "tr": "доверие слухам {}", "sk": "скептиков {} %",
}
VARIANT_NAMES = {"a": "у A", "b": "у B", "mid": "посреди коридора"}
# доли в долях единицы, а не в процентах
FRACTION_TOKENS = ("tr",)
TEXT = "#191919"
MUTED = "#6b6b6b"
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


def save(fig, out):
    """Сохранить и закрыть рисунок."""
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def stats_by(data, key, metric):
    """Среднее, std, сколько прогонов с числом (count) и всего прогонов (runs) по key."""
    grouped = data.groupby(key)[metric]
    stats = grouped.agg(["mean", "std", "count"])
    stats["runs"] = grouped.size()
    return stats


def note_runs(ax, xs, stats, metric):
    """Подписать над точкой, по скольким прогонам среднее, если не по всем: «6/10».

    Если T95 нет ни в одном прогоне, точки нет вовсе, а подпись «0/10» стоит у нуля.
    """
    if metric not in TIME_METRICS:
        return
    for x, (_, row) in zip(xs, stats.iterrows()):
        if row["count"] < row["runs"]:
            y = 0 if row["count"] == 0 else row["mean"] + np.nan_to_num(row["std"])
            ax.annotate(f"{int(row['count'])}/{int(row['runs'])}", (x, y),
                        textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=8, color=MUTED)


def summarize(df):
    """Среднее, std, число прогонов и полуширина 95 % доверительного интервала по конфигам.

    count — по скольким прогонам посчитано среднее: у T95 и T100 он меньше числа прогонов,
    если в части прогонов вышли не все (там nan, и pandas их пропускает).
    """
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
    table.insert(0, "runs", grouped.size())
    return table.reset_index()


def mean_std(values, unit, digits=0):
    """«среднее ± std единица»; std не пишется, если значение одно."""
    values = values.dropna()
    if values.empty:
        return "—"
    text = f"{values.mean():.{digits}f}"
    if len(values) > 1:
        text += f" ± {values.std():.{digits}f}"
    return f"{text} {unit}".strip()


def text_table(df):
    """Таблица для записки: по строке на конфиг, значения уже записаны текстом.

    У T95 и T100 в скобках — по скольким прогонам из всех посчитано среднее, например
    «177 ± 31 с (6 из 10)»: иначе кажется, что среднее по всем прогонам.
    """
    rows = []
    keys = ["series", "config", "mechanism", "n_agents"]
    for (series, config, mech, n), runs in df.groupby(keys, sort=False):
        row = {"series": series, "config": config, "mechanism": mech, "n_agents": n,
               "runs": len(runs)}
        for metric in TIME_METRICS:
            count = runs[metric].notna().sum()
            row[metric] = f"{mean_std(runs[metric], 'с')} ({count} из {len(runs)})"
        row["evacuated"] = mean_std(runs["evacuated_share"], "%", 1)
        row["victims"] = mean_std(runs["victims"], "", 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_vs_agents(df, series, metric, ylabel, out, mechanisms=None):
    """Линии «метрика от числа агентов» по механизмам, усы — стандартное отклонение."""
    data = df[df["series"] == series]
    if mechanisms is not None:
        data = data[data["mechanism"].isin(mechanisms)]
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for mech in [m for m in COLORS if m in set(data["mechanism"])]:
        stats = stats_by(data[data["mechanism"] == mech], "n_agents", metric)
        ax.errorbar(stats.index, stats["mean"], yerr=stats["std"],
                    label=NAMES[mech], color=COLORS[mech], linewidth=2,
                    marker="o", markersize=7, capsize=4)
        note_runs(ax, stats.index, stats, metric)
    style(ax, f"{ylabel}: {TITLES.get(series, series)}", "Число агентов", ylabel)
    ax.set_xticks(sorted(data["n_agents"].unique()))
    ax.legend(frameon=False)
    save(fig, out)


def plot_exits(df, series, out, n_agents=200):
    """Столбцы: сколько людей в среднем вышло через каждый выход, по механизмам, усы — std."""
    data = df[(df["series"] == series) & (df["n_agents"] == n_agents)]
    exit_cols = [c for c in df.columns if c.startswith("exit_") and c != "exit_cv"]
    if data.empty or not exit_cols:
        return
    grouped = data.groupby("mechanism")[exit_cols]
    means, stds = grouped.mean(), grouped.std().fillna(0)
    mechs = [m for m in COLORS if m in means.index]
    x = np.arange(len(exit_cols))
    width = 0.8 / len(mechs)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, mech in enumerate(mechs):
        ax.bar(x + i * width, means.loc[mech, exit_cols], width * 0.92,
               yerr=stds.loc[mech, exit_cols], capsize=3,
               color=COLORS[mech], label=NAMES[mech])
    ax.set_xticks(x + width * (len(mechs) - 1) / 2, [c.removeprefix("exit_") for c in exit_cols])
    style(ax, f"Загрузка выходов, {n_agents} агентов: {TITLES.get(series, series)}",
          "Выход", "Вышло человек (среднее)")
    ax.legend(frameon=False)
    save(fig, out)


def coord_param(config):
    """Что меняется в конфиге coord: coord_combined_i4 -> ("i", 4), _g05 -> ("g", 5)."""
    token = config.rsplit("_", 1)[-1]
    return token[0], int(token[1:])


def plot_coord(df, metric, ylabel, out):
    """Метрика от числа информаторов (слева) и от доли проводников (справа).

    Слева — информаторы и combined при 5 % проводников, справа — проводники и combined при
    4 информаторах.
    """
    data = df[df["series"] == "coord"]
    if data.empty:
        return
    params = [coord_param(c) for c in data["config"]]
    data = data.assign(kind=[k for k, _ in params], param=[v for _, v in params])
    panels = [("i", "Число информаторов", ("informers", "combined")),
              ("g", "Доля проводников, %", ("guides", "combined"))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (kind, xlabel, mechs) in zip(axes, panels):
        part = data[data["kind"] == kind]
        for mech in mechs:
            stats = stats_by(part[part["mechanism"] == mech], "param", metric)
            if stats.empty:
                continue
            ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], color=COLORS[mech],
                        label=NAMES[mech], linewidth=2, marker="o", markersize=7, capsize=4)
            note_runs(ax, stats.index, stats, metric)
        ax.set_xticks(sorted(part["param"].unique()))
        style(ax, f"{ylabel}: {TITLES['coord']}", xlabel, ylabel)
        ax.legend(frameon=False)
    save(fig, out)


def variant_of(config, mechanism):
    """Вариант серии из имени конфига: lies_informers_p010 -> p010."""
    parts = config.split("_")
    rest = parts[1:]
    if rest and rest[0] == mechanism:
        rest = rest[1:]
    return "_".join(rest)


def variant_label(variant):
    """Подпись варианта по-русски: p010 -> «паникёров 10 %»."""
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
    if data.empty or metric not in data:
        return
    data = data.assign(variant=[variant_of(c, m) for c, m in
                                zip(data["config"], data["mechanism"])])
    variants = list(dict.fromkeys(data["variant"]))
    mechs = [m for m in COLORS if m in set(data["mechanism"])]
    width = 0.8 / len(mechs)
    x = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(variants) + 2), 4.5))
    for i, mech in enumerate(mechs):
        stats = stats_by(data[data["mechanism"] == mech], "variant", metric).reindex(variants)
        stats = stats.dropna(subset=["runs"])
        xs = x[[variants.index(v) for v in stats.index]] + i * width
        ax.bar(xs, stats["mean"], width * 0.92, yerr=stats["std"].fillna(0),
               color=COLORS[mech], label=NAMES[mech], capsize=3)
        note_runs(ax, xs, stats, metric)
    ax.set_xticks(x + width * (len(mechs) - 1) / 2, [variant_label(v) for v in variants],
                  rotation=30 if len(variants) > 4 else 0, ha="right" if len(variants) > 4
                  else "center")
    # все метрики не меньше 0; рамка по x — чтобы подпись «0/10» у пустого столбца была видна
    ax.set_ylim(bottom=0)
    ax.set_xlim(x[0] - 0.3, x[-1] + 0.9)
    style(ax, f"{ylabel}: {TITLES.get(series, series)}", "", ylabel)
    # легенда справа от графика: столбцы доли вышедших доходят до 100 % и закрыли бы её
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, out)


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
    """Прочитать CSV и сохранить графики и таблицы в results/plots/."""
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
    # utf-8-sig: так Excel открывает русские буквы без перекодировки
    text_table(df).to_csv(args.out / "table.csv", index=False, encoding="utf-8-sig")
    for series in AGENT_SERIES:
        for metric, ylabel in MAIN_PLOTS:
            plot_vs_agents(df, series, metric, ylabel, args.out / f"{series}_{metric}.png")
        plot_exits(df, series, args.out / f"{series}_exits.png")
        plot_vs_agents(df, series, "messages", "Сообщений информаторов",
                       args.out / f"{series}_messages.png", ("informers", "combined"))
    for metric, ylabel in MAIN_PLOTS:
        plot_coord(df, metric, ylabel, args.out / f"coord_{metric}.png")
    for series, plots in VARIANT_PLOTS.items():
        for metric, ylabel in plots:
            plot_variants(df, series, metric, ylabel, args.out / f"{series}_{metric}.png")

    for path in sorted((args.csv.parent / "heatmaps").glob("*.npy")):
        plot_heatmap(path, args.configs, args.out / f"heatmap_{path.stem}.png")
    print(f"Графики, summary.csv и table.csv сохранены в {args.out}")


if __name__ == "__main__":
    main()
