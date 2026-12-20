
import os
import numpy as np
from train1 import train

os.makedirs("models", exist_ok=True)

GAMMA_VALUES = [0.2, 0.95]
ALGORITHMS = ["Q-Learning", "SARSA"]

for gamma in GAMMA_VALUES:
    for algorithm in ALGORITHMS:

        print("\n" + "=" * 65)
        print("GAMMA EXPERIMENT")
        print("Algorithm:", algorithm)
        print("Gamma:", gamma)
        print("=" * 65)

        Q, rewards = train(
            algorithm=algorithm,
            episodes=20000,
            lambda_ns=1.2,
            lambda_ew=0.4,
            switch_cost=2.0,
            gamma=gamma,
            seed=42
        )

        algorithm_name = algorithm.lower().replace("-", "_")
        gamma_name = str(gamma).replace(".", "_")

        filename = f"models/{algorithm_name}_gamma_{gamma_name}"

        np.save(filename + ".npy", Q)
        np.save(filename + "_rewards.npy", rewards)

        print("\nModel saved:", filename)
        print(
            "Last 100 episodes average reward:",
            round(np.mean(rewards[-100:]), 2)
        )

print("\nGAMMA EXPERIMENT COMPLETED!")
