"""Визуализация в реальном времени (участник 2)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap

# 0 пол, 1 стена, 2 открытый выход, 3 закрытый выход
PLAN_COLORS = ListedColormap(["white", "black", "limegreen", "red"])


def plan_image(model):
    """Сетка с отмеченными выходами для фона."""
    img = model.grid.copy()
    for exit_id, cells in model.exits.items():
        for r, c in cells:
            img[r, c] = 3 if exit_id in model.blocked else 2
    return img


def xy(cells):
    """Клетки (row, col) в точки (x, y) для scatter."""
    if not cells:
        return np.empty((0, 2))
    return np.array(cells)[:, ::-1]


def run_animation(model):
    """Показать анимацию: план, агенты по состоянию, выходы, метрики."""
    fig, ax = plt.subplots()
    plan = ax.imshow(plan_image(model), cmap=PLAN_COLORS, vmin=0, vmax=3)
    people = ax.scatter([], [], c=[], cmap="coolwarm", vmin=0, vmax=1, s=30)
    guides = ax.scatter([], [], marker="*", s=150, c="gold", edgecolors="black",
                        label="Проводник")
    # информаторы отступают от огня и уходят с постов, поэтому рисуются на каждом кадре
    informers = ax.scatter([], [], marker="^", s=80, c="purple",
                           label="Информатор" if model.informers else None)
    fig.colorbar(people, ax=ax, label="Паника")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2, frameon=False)
    ax.set_xticks([])
    ax.set_yticks([])

    def draw():
        plan.set_data(plan_image(model))
        humans = [a for a in model.agents if not a.is_guide]
        people.set_offsets(xy([a.pos for a in humans]))
        people.set_array(np.array([a.panic for a in humans]))
        guides.set_offsets(xy([a.pos for a in model.agents if a.is_guide]))
        informers.set_offsets(xy([i.pos for i in model.informers]))
        ax.set_title(f"Шаг {model.step_count}, осталось {len(model.agents)}, "
                     f"вышло {len(model.evacuated)}")

    def frames():
        while not model.is_finished():
            yield

    def update(_):
        model.step()
        draw()

    draw()
    interval = model.config["step_seconds"] * 1000
    anim = FuncAnimation(fig, update, frames=frames, interval=interval,
                         repeat=False, cache_frame_data=False)
    plt.show()
    return anim
