import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("plots", exist_ok=True)

MODELS = [
    ("Q-Learning", "models/q_learning_gamma_0_95.npy"),
    ("SARSA", "models/sarsa_gamma_0_95.npy"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

for row, (algorithm, model_path) in enumerate(MODELS):

    Q = np.load(model_path)

    for phase in [0, 1]:

        policy = np.zeros((21, 21), dtype=int)

        for q_ns in range(21):
            for q_ew in range(21):

                state = (q_ns, q_ew, phase, 0)

                action = int(np.argmax(Q[state]))

                policy[q_ns, q_ew] = action

        ax = axes[row, phase]

        image = ax.imshow(
            policy,
            origin="lower",
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            aspect="auto"
        )

        ax.set_title(
            f"{algorithm} | "
            f"{'NS Green' if phase == 0 else 'EW Green'}"
        )

        ax.set_xlabel("EW Queue")
        ax.set_ylabel("NS Queue")

        ax.set_xticks(range(0, 21, 2))
        ax.set_yticks(range(0, 21, 2))

        ax.grid(False)

        for q_ns in range(21):
            for q_ew in range(21):
                ax.text(
                    q_ew,
                    q_ns,
                    str(policy[q_ns, q_ew]),
                    ha="center",
                    va="center",
                    fontsize=6
                )

fig.suptitle(
    "Traffic Light Control Policy Heatmap (Gamma = 0.95)",
    fontsize=15
)

colorbar = fig.colorbar(
    image,
    ax=axes.ravel().tolist(),
    ticks=[0, 1],
    shrink=0.8
)

colorbar.ax.set_yticklabels(["Keep Phase (0)", "Switch Phase (1)"])

plt.savefig("plots/policy_heatmap.png", dpi=300, bbox_inches="tight")

plt.show()

print("Policy heatmap saved to plots/policy_heatmap.png")