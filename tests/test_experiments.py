"""Тесты генератора конфигов серий и подписей графиков (участник 3)."""

import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import make_configs
import plot_results

SERIES_SIZES = {
    "scale": 9, "blocked": 9, "coord": 6, "knowledge": 12, "premove": 6, "contagion": 18,
    "rumors": 16, "trust": 10, "groups": 21, "fire": 9,
}


def test_make_configs_writes_every_series(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(make_configs, "OUT", tmp_path)
    make_configs.main()
    files = sorted(tmp_path.glob("*.yaml"))
    assert Counter(f.stem.split("_")[0] for f in files) == SERIES_SIZES
    rumors = yaml.safe_load((tmp_path / "rumors_informers_p010_ex.yaml").read_text("utf-8"))
    assert rumors["share_panickers"] == 0.1 and rumors["lie_modes"] == ["exaggerate"]
    assert rumors["panic_contagion"] == 0.2 and rumors["block_exit"]["exit"] == "B"
    assert rumors["n_agents"] == 400
    trust = yaml.safe_load((tmp_path / "trust_guides_sk050.yaml").read_text("utf-8"))
    assert trust["n_agents"] == 400 and trust["share_skeptics"] == 0.5
    coord = yaml.safe_load((tmp_path / "coord_informers_2.yaml").read_text("utf-8"))
    frkt = yaml.safe_load((ROOT / "configs" / "frkt.yaml").read_text("utf-8"))
    assert coord["informer_positions"] == frkt["informer_candidates"][:2]


def test_variant_names_and_labels():
    assert plot_results.variant_of("rumors_informers_p010_ex", "informers") == "p010_ex"
    assert plot_results.variant_of("contagion_baseline_400_c020", "baseline") == "400_c020"
    assert plot_results.variant_label("p010_ex") == "паникёров 10 %, преувеличение"
    assert plot_results.variant_label("400_c020") == "400 чел., заражение 0.2"
    assert plot_results.variant_label("tr050") == "доверие слухам 0.5"
    assert plot_results.variant_label("g020_w10") == "в группах 20 %, ждут 10 с"
