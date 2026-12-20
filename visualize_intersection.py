
import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle, Circle

from env import TrafficLightEnv


# ==========================================
# 1. LOAD TRAINED Q-LEARNING MODEL
# ==========================================

Q = np.load("models/q_learning_gamma_0_95.npy")

env = TrafficLightEnv(
    lambda_ns=1.2,
    lambda_ew=0.4,
    switch_cost=2.0,
    max_steps=300
)

state, info = env.reset(seed=42)

os.makedirs("plots", exist_ok=True)


# ==========================================
# 2. CREATE FIGURE
# ==========================================

fig, ax = plt.subplots(figsize=(9, 9))


# ==========================================
# 3. DRAW INTERSECTION
# ==========================================

def draw_intersection(state):

    q_ns, q_ew, phase, yellow = state

    ax.clear()

    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect("equal")
    ax.set_facecolor("#38734a")

    # Vertical road
    ax.add_patch(
        Rectangle(
            (-1.8, -6),
            3.6,
            12,
            color="#444444"
        )
    )

    # Horizontal road
    ax.add_patch(
        Rectangle(
            (-6, -1.8),
            12,
            3.6,
            color="#444444"
        )
    )

    # Road markings
    ax.plot(
        [0, 0], [-6, 6],
        "--",
        color="white",
        alpha=0.6
    )

    ax.plot(
        [-6, 6], [0, 0],
        "--",
        color="white",
        alpha=0.6
    )

    # Stop lines
    ax.plot(
        [-1.8, 1.8],
        [-2.2, -2.2],
        color="white",
        linewidth=3
    )

    ax.plot(
        [-2.2, -2.2],
        [-1.8, 1.8],
        color="white",
        linewidth=3
    )

    # ======================================
    # NS QUEUE - BLUE CARS
    # ======================================

    for i in range(q_ns):

        y = -2.6 - i * 0.16

        if y > -5.8:

            ax.add_patch(
                Rectangle(
                    (-1.25, y),
                    0.5,
                    0.35,
                    color="#42a5f5",
                    ec="white"
                )
            )

    # ======================================
    # EW QUEUE - ORANGE CARS
    # ======================================

    for i in range(q_ew):

        x = -2.6 - i * 0.16

        if x > -5.8:

            ax.add_patch(
                Rectangle(
                    (x, 0.75),
                    0.35,
                    0.5,
                    color="#ffb74d",
                    ec="white"
                )
            )

    # ======================================
    # TRAFFIC LIGHT COLORS
    # ======================================

    if yellow > 0:

        ns_color = "yellow"
        ew_color = "yellow"

    elif phase == 0:

        ns_color = "lime"
        ew_color = "red"

    else:

        ns_color = "red"
        ew_color = "lime"

    # NS traffic light
    ax.add_patch(
        Circle(
            (2.5, -2.5),
            0.35,
            color=ns_color
        )
    )

    # EW traffic light
    ax.add_patch(
        Circle(
            (-2.5, 2.5),
            0.35,
            color=ew_color
        )
    )

    # ======================================
    # INFORMATION PANEL
    # ======================================

    ax.text(
        0,
        5.3,
        f"NS Queue: {q_ns}",
        ha="center",
        fontsize=13,
        color="white",
        weight="bold"
    )

    ax.text(
        0,
        4.8,
        f"EW Queue: {q_ew}",
        ha="center",
        fontsize=13,
        color="#ffb74d",
        weight="bold"
    )

    current_phase = (
        "NS Green" if phase == 0 else "EW Green"
    )

    ax.text(
        0,
        4.3,
        f"Current phase: {current_phase}",
        ha="center",
        fontsize=12,
        color="white"
    )

    if yellow > 0:

        ax.text(
            0,
            3.8,
            "YELLOW LIGHT - Switching",
            ha="center",
            fontsize=11,
            color="yellow",
            weight="bold"
        )

    ax.text(
        0,
        -5.5,
        "Adaptive Traffic Light Control",
        ha="center",
        fontsize=11,
        color="white"
    )

    ax.axis("off")

# ==========================================
# 4. ANIMATION UPDATE
# ==========================================

def update(frame):

    global state

    # Agent selects action using Q-table
    action = int(np.argmax(Q[tuple(state)]))

    # Environment performs one step
    next_state, reward, terminated, truncated, info = env.step(action)

    state = next_state

    # Reset after episode ends
    if terminated or truncated:

        state, info = env.reset()

    # Draw updated state
    draw_intersection(state)

    return []


# ==========================================
# 5. INITIAL FRAME
# ==========================================

def init():

    draw_intersection(state)

    return []


# ==========================================
# 6. CREATE ANIMATION
# ==========================================

animation = FuncAnimation(
    fig,
    update,
    init_func=init,
    frames=300,
    interval=500,
    repeat=False,
    blit=False,
    cache_frame_data=False
)


# ==========================================
# 7. SAVE GIF
# ==========================================

output_path = "plots/intersection_simulation.gif"

print("Saving animation...")
print("Please wait...")

animation.save(
    output_path,
    writer=PillowWriter(fps=2)
)

print("\nAnimation saved successfully!")
print("File:", output_path)

plt.close(fig)
