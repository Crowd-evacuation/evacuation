"""Тесты слухов, паникёров и лжи (участник 3)."""

from pathlib import Path

import pytest

from evacuation import rumors
from evacuation.agents import Evacuee
from evacuation.beliefs import Beliefs, source_weight
from evacuation.config import load_config
from evacuation.messages import Message, exit_status
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


class Listener(Evacuee):
    """Человек, который принимает сообщения через Beliefs и пересказывает новости.

    Так подключение будет сделано в agents.py (участник 2); здесь — только для тестов.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beliefs = Beliefs(self.model)

    def receive(self, message):
        weight = source_weight(self, message.source)
        if weight == 0:
            return
        self.known_exits.add(message.exit_id)
        if self.beliefs.hear(message.exit_id, message.status, weight):
            self.known_blocked = self.beliefs.blocked_exits()
            rumors.note_news(self, message.exit_id, message.status)
        self.choose_exit()


def room(**params):
    """Тестовая комната без людей, слухи включены."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(rumor_repeats=3, rumor_cooldown=3, talk_radius=2)
    config.update(params)
    return EvacuationModel(config, populate=False)


def add(model, pos, known=("A", "B")):
    """Поставить слушателя в клетку pos."""
    agent = Listener(model, pos, known, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def test_message_source_defaults_to_informer():
    assert exit_status("A", "free", 0, 1).source == "informer"
    with pytest.raises(ValueError):
        Message("exit_status", "A", "free", 0, 1, source="radio")


def test_rumor_counts_in_rumors_sent_not_messages():
    model = room()
    sender = add(model, (5, 5))
    add(model, (5, 6))
    model.send_message(sender, exit_status("A", "blocked", 0, sender.id, "rumor"), 2)
    assert model.rumors_sent == 1
    assert model.messages_sent == 0


def test_rumor_reaches_only_talk_radius():
    model = room()
    teller = add(model, (5, 5))
    near = add(model, (5, 7))               # 2 клетки
    far = add(model, (5, 9))                # 4 клетки
    rumors.note_news(teller, "A", "blocked")
    rumors.share_news(teller)
    assert "A" in near.known_blocked
    assert "A" not in far.known_blocked
    assert model.rumors_sent == 1


def test_rumor_spreads_further_through_believers():
    model = room()
    teller = add(model, (5, 5))
    middle = add(model, (5, 7))
    far = add(model, (5, 9))
    rumors.note_news(teller, "A", "blocked")
    rumors.share_news(teller)
    rumors.share_news(middle)               # поверил и пересказал дальше
    assert "A" in far.known_blocked


def test_news_is_told_at_most_rumor_repeats_times():
    model = room(rumor_repeats=2, rumor_cooldown=0)
    teller = add(model, (5, 5))
    rumors.note_news(teller, "A", "blocked")
    for col in range(6, 8):
        for row in range(4, 7):
            add(model, (row, col))          # каждый раз рядом новый слушатель
            rumors.share_news(teller)
            model.step_count += 1
    assert model.rumors_sent == 2


def test_no_repeat_to_those_who_heard_and_cooldown():
    model = room(rumor_cooldown=3)          # 3 с = 10 шагов
    teller = add(model, (5, 5))
    add(model, (5, 6))
    rumors.note_news(teller, "A", "blocked")
    rumors.share_news(teller)
    rumors.share_news(teller)               # все рядом уже слышали
    assert model.rumors_sent == 1
    add(model, (6, 5))
    model.step_count += 5
    rumors.share_news(teller)               # пауза ещё не прошла
    assert model.rumors_sent == 1
    model.step_count += 5
    rumors.share_news(teller)
    assert model.rumors_sent == 2


def test_no_rumors_when_repeats_is_zero():
    model = room(rumor_repeats=0)
    teller = add(model, (5, 5))
    add(model, (5, 6))
    rumors.note_news(teller, "A", "blocked")
    rumors.share_news(teller)
    assert model.rumors_sent == 0


def panicker(model, pos, panic):
    """Паникёр с выбранной паникой, идущий к A."""
    agent = add(model, pos)
    agent.is_panicker = True
    agent.panic = panic
    agent.target_exit = "A"
    return agent


def test_panicker_below_threshold_is_silent():
    model = room(lie_modes=["deny"])
    liar = panicker(model, (5, 5), panic=0.5)
    liar.known_blocked = {"B"}
    add(model, (5, 6))
    assert rumors.maybe_lie(liar) is None
    assert model.rumors_sent == 0


def test_deny_lie_is_counted_and_moves_listener():
    model = room(lie_modes=["deny"])
    model.block_exit("B")
    liar = panicker(model, (5, 5), panic=0.9)
    liar.known_blocked = {"B"}
    listener = add(model, (5, 6))
    listener.beliefs.hear("B", "blocked", 0.4)     # слышал «закрыт» от кого-то
    listener.known_blocked = {"B"}
    assert rumors.maybe_lie(liar) == "deny"
    assert "B" not in listener.known_blocked       # поверил лжи
    assert liar.known_blocked == {"B"}             # сам паникёр мнения не меняет
    assert model.lies_sent == 1


def test_who_saw_exit_does_not_believe_lie():
    model = room(lie_modes=["deny"])
    model.block_exit("B")
    liar = panicker(model, (5, 5), panic=0.9)
    liar.known_blocked = {"B"}
    witness = add(model, (5, 6))
    witness.beliefs.see("B", blocked=True)
    witness.known_blocked = {"B"}
    rumors.maybe_lie(liar)
    assert "B" in witness.known_blocked


def crowd_around(model, center, n):
    """Поставить n людей вплотную вокруг клетки center."""
    r, c = center
    cells = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
    return [add(model, cell) for cell in cells[:n]]


def test_exaggeration_turns_listeners_away_from_exit():
    model = room(lie_modes=["exaggerate"])
    liar = panicker(model, (5, 5), panic=0.9)
    crowd = crowd_around(model, (5, 5), model.config["panic_crowd_limit"])
    assert rumors.maybe_lie(liar) == "exaggerate"
    assert all("A" in a.known_blocked for a in crowd)
    assert all(a.target_exit == "B" for a in crowd)   # ушли от выхода паникёра
    assert model.lies_sent == 1


def test_no_exaggeration_without_crowd():
    model = room(lie_modes=["exaggerate"])
    liar = panicker(model, (5, 5), panic=0.9)
    add(model, (5, 6))
    assert rumors.maybe_lie(liar) is None


def test_accidental_truth_is_not_a_lie():
    model = room(lie_modes=["exaggerate"])
    model.block_exit("A")                            # выход паникёра и правда закрыт
    liar = panicker(model, (5, 5), panic=0.9)
    crowd_around(model, (5, 5), model.config["panic_crowd_limit"])
    assert rumors.maybe_lie(liar) == "exaggerate"
    assert model.rumors_sent == 1
    assert model.lies_sent == 0


def test_liar_keeps_quiet_about_truth_of_same_exit():
    model = room(lie_modes=["deny"])
    liar = panicker(model, (5, 5), panic=0.9)
    liar.known_blocked = {"B"}
    add(model, (5, 6))
    rumors.note_news(liar, "B", "blocked")           # правда, как он её видит
    rumors.share_news(liar)
    assert model.rumors_sent == 0                    # пока врёт про B, правду про B молчит


def test_both_lies_choose_randomly_with_model_rng():
    modes = set()
    for seed in range(10):
        model = room(seed=seed)
        liar = panicker(model, (5, 5), panic=0.9)
        liar.known_blocked = {"B"}
        crowd_around(model, (5, 5), model.config["panic_crowd_limit"])
        modes.add(rumors.maybe_lie(liar))
    assert modes == {"exaggerate", "deny"}
