import os
import numpy as np
from train1 import train

os.makedirs("models", exist_ok=True)

ALGORITHMS = ["Q-Learning", "SARSA"]

for algorithm in ALGORITHMS:

    print("\nASYMMETRIC TRAFFIC EXPERIMENT")
    print("=" * 60)

    Q, rewards = train(
        algorithm=algorithm,
        episodes=20000,
        lambda_ns=1.2,
        lambda_ew=0.4,
        gamma=0.95,
        switch_cost=2.0,
        seed=42
    )

    name = algorithm.lower().replace("-", "_")

    np.save(
        f"models/{name}_asymmetric.npy",
        Q
    )

    np.save(
        f"models/{name}_asymmetric_rewards.npy",
        rewards
    )

    print("Model saved:", name)

print("\nASYMMETRIC TRAINING COMPLETED")