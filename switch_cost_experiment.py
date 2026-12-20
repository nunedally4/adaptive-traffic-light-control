
import os
import numpy as np

from train1 import train

os.makedirs("models", exist_ok=True)

SWITCH_COSTS = [0.0, 2.0, 10.0]
ALGORITHMS = ["Q-Learning", "SARSA"]

for cost in SWITCH_COSTS:

    for algorithm in ALGORITHMS:

        print("\n" + "=" * 60)
        print("SWITCH COST EXPERIMENT")
        print("Algorithm:", algorithm)
        print("Switch cost:", cost)
        print("=" * 60)

        Q, rewards = train(
            algorithm=algorithm,
            episodes=20000,
            lambda_ns=1.2,
            lambda_ew=0.4,
            gamma=0.95,
            switch_cost=cost,
            seed=42
        )

        name = algorithm.lower().replace("-", "_")

        filename = (
            f"models/{name}_cost_{int(cost)}"
        )

        np.save(filename + ".npy", Q)

        np.save(
            filename + "_rewards.npy",
            rewards
        )

        print("Model saved:", filename)

print("\nSWITCH COST EXPERIMENT COMPLETED")
