import os
import numpy as np
import matplotlib.pyplot as plt

from train1 import train


SEEDS = [42, 123, 456]
EPISODES = 20000
WINDOW = 50

ALGORITHMS = ["Q-Learning", "SARSA"]

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)


def moving_average(values, window=50):

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


def multi_seed_experiment():

    results = {}

    for algorithm in ALGORITHMS:

        all_rewards = []

        for seed in SEEDS:

            print("\n" + "=" * 60)
            print("Algorithm:", algorithm)
            print("Seed:", seed)
            print("=" * 60)

            Q, rewards = train(
                algorithm=algorithm,
                episodes=EPISODES,
                seed=seed
            )

            all_rewards.append(rewards)

            name = algorithm.lower().replace("-", "_")

            np.save(
                f"models/{name}_seed_{seed}.npy",
                Q
            )

            np.save(
                f"models/{name}_rewards_seed_{seed}.npy",
                rewards
            )

        results[algorithm] = np.array(all_rewards)

    return results


def plot_results(results):

    plt.figure(figsize=(12, 6))

    for algorithm, rewards in results.items():

        smoothed = np.array([
            moving_average(run, WINDOW)
            for run in rewards
        ])

        mean = np.mean(smoothed, axis=0)
        std = np.std(smoothed, axis=0)

        x = np.arange(WINDOW, EPISODES + 1)

        plt.plot(
            x,
            mean,
            label=algorithm
        )

        plt.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.2
        )

    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Q-Learning vs SARSA: Mean ± Std")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "plots/multi_seed_comparison.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":

    results = multi_seed_experiment()

    plot_results(results)

    print("\nMULTI-SEED EXPERIMENT COMPLETED")