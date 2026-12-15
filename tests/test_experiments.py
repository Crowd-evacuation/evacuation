"""Тесты генератора конфигов серий и подписей графиков (участник 3)."""

import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import make_configs
import plot_results

SERIES_SIZES = {
    "scale": 12, "blocked": 12, "coord": 12, "knowledge": 16, "groups": 12, "fire": 12,
    "lies": 16, "trust": 24,
}


def load(folder, name):
    """Прочитать сгенерированный конфиг (без extends)."""
    return yaml.safe_load((folder / f"{name}.yaml").read_text("utf-8"))


def test_make_configs_writes_every_series(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(make_configs, "OUT", tmp_path)
    make_configs.main()
    files = sorted(tmp_path.glob("*.yaml"))
    assert Counter(f.stem.split("_")[0] for f in files) == SERIES_SIZES
    assert sum(SERIES_SIZES.values()) == 116
    for f in files:
        assert load(tmp_path, f.stem)["extends"] == "../frkt.yaml"

    lies = load(tmp_path, "lies_combined_p030")
    assert lies["share_panickers"] == 0.3 and lies["n_agents"] == 400
    assert lies["block_exit"]["exit"] == "B"
    skeptics = load(tmp_path, "trust_guides_sk050")
    assert skeptics["share_skeptics"] == 0.5 and "trust_rumor" not in skeptics   # 0,8
    assert load(tmp_path, "trust_baseline_tr000")["trust_rumor"] == 0.0

    frkt = yaml.safe_load((ROOT / "configs" / "frkt.yaml").read_text("utf-8"))
    candidates = frkt["informer_candidates"]
    assert load(tmp_path, "coord_informers_i2")["informer_positions"] == candidates[:2]
    by_informers = load(tmp_path, "coord_combined_i8")
    assert by_informers["informer_positions"] == candidates[:8]
    assert by_informers["share_guides"] == 0.05
    by_guides = load(tmp_path, "coord_combined_g10")
    assert by_guides["informer_positions"] == candidates[:4]
    assert by_guides["share_guides"] == 0.1
    # «4 информатора + 5 % проводников» в обоих видах combined — один и тот же конфиг
    assert load(tmp_path, "coord_combined_i4") == load(tmp_path, "coord_combined_g05")


def test_variant_names_and_labels():
    assert plot_results.variant_of("lies_informers_p010", "informers") == "p010"
    assert plot_results.variant_label("p010") == "паникёров 10 %"
    assert plot_results.variant_label("tr050") == "доверие слухам 0.5"
    assert plot_results.variant_label("sk030") == "скептиков 30 %"
    assert plot_results.variant_label("k065") == "знают все 65 %"
    assert plot_results.coord_param("coord_combined_g05") == ("g", 5)


def test_table_shows_how_many_runs_have_t95():
    df = pd.DataFrame({
        "series": "blocked", "config": "blocked_informers_200", "mechanism": "informers",
        "n_agents": 200, "t95": [150.0, 200.0, math.nan], "t100": math.nan,
        "evacuated_share": [100.0, 100.0, 90.0], "victims": 0,
    })
    row = plot_results.text_table(df).iloc[0]
    assert row["t95"] == "175 ± 35 с (2 из 3)"
    assert row["t100"] == "— (0 из 3)"
    assert row["evacuated"] == "96.7 ± 5.8 %"


def test_plots_are_built_from_csv(tmp_path):
    rows = []
    for series, config, mech, n in [
        ("blocked", "blocked_combined_200", "combined", 200),
        ("blocked", "blocked_baseline_200", "baseline", 200),
        ("coord", "coord_combined_i2", "combined", 200),
        ("coord", "coord_guides_g05", "guides", 200),
        ("lies", "lies_informers_p020", "informers", 400),
        ("fire", "fire_guides_mid", "guides", 200),
    ]:
        for seed, t95 in ((1, 100.0), (2, math.nan)):
            rows.append({"series": series, "config": config, "mechanism": mech,
                         "n_agents": n, "seed": seed, "blocked": "B", "t95": t95,
                         "t100": t95, "evacuated": n if seed == 1 else n - 5, "messages": 3,
                         "victims": 0, "exit_A": n, "exit_B": 0})
    csv = tmp_path / "runs.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    plot_results.main(["--csv", str(csv), "--out", str(tmp_path / "plots")])
    made = {p.name for p in (tmp_path / "plots").iterdir()}
    for name in ("summary.csv", "table.csv", "blocked_t95.png", "blocked_exits.png",
                 "coord_t95.png", "lies_evacuated_share.png", "fire_victims.png"):
        assert name in made, name
