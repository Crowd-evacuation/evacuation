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


def run_animation(model):
    """Показать анимацию: план, агенты по состоянию, выходы, метрики."""
    fig, ax = plt.subplots()
    plan = ax.imshow(plan_image(model), cmap=PLAN_COLORS, vmin=0, vmax=3)
    dots = ax.scatter([], [], c=[], cmap="coolwarm", vmin=0, vmax=1, s=30)
    fig.colorbar(dots, ax=ax, label="Паника")
    ax.set_xticks([])
    ax.set_yticks([])

    def draw():
        plan.set_data(plan_image(model))
        if model.agents:
            pos = np.array([a.pos for a in model.agents])
            dots.set_offsets(pos[:, ::-1])
            dots.set_array(np.array([a.panic for a in model.agents]))
        else:
            dots.set_offsets(np.empty((0, 2)))
        ax.set_title(f"Шаг {model.step_count}, осталось {len(model.agents)}")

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
