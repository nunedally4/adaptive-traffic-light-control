
import numpy as np

from env import TrafficLightEnv
from baseline import FixedTimeController


# Load trained models
Q_learning = np.load("models/q_learning.npy")
Q_sarsa = np.load("models/sarsa.npy")


def evaluate(algorithm, episodes=100):

    env = TrafficLightEnv()

    controller = FixedTimeController(
        green_duration=10
    )

    rewards = []
    average_queues = []
    maximum_queues = []
    total_switches = []

    for episode in range(episodes):

        state, info = env.reset(
            seed=30000 + episode
        )

        controller.reset()

        total_reward = 0
        queues = []
        switches = 0

        for step in range(env.max_steps):

            # Select action
            if algorithm == "Fixed-time":

                action = controller.select_action(state)

            elif algorithm == "Q-Learning":

                action = int(
                    np.argmax(Q_learning[tuple(state)])
                )

            elif algorithm == "SARSA":

                action = int(
                    np.argmax(Q_sarsa[tuple(state)])
                )

            else:
                raise ValueError("Unknown algorithm")

            # Count actual switches
            if action == 1 and state[3] == 0:
                switches += 1

            # Perform action
            state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward

            queues.append(
                int(state[0] + state[1])
            )

            if terminated or truncated:
                break

        # Store episode results
        rewards.append(total_reward)

        average_queues.append(
            np.mean(queues)
        )

        maximum_queues.append(
            max(queues)
        )

        total_switches.append(switches)

    # Print results
    print("\n" + algorithm)
    print("-" * 50)

    print(f"Episodes: {episodes}")

    print(
        f"Average total reward: "
        f"{np.mean(rewards):.2f}"
    )

    print(
        f"Reward standard deviation: "
        f"{np.std(rewards):.2f}"
    )

    print(
        f"Average reward per step: "
        f"{np.mean(rewards) / env.max_steps:.2f}"
    )

    print(
        f"Average queue: "
        f"{np.mean(average_queues):.2f}"
    )

    print(
        f"Average maximum queue: "
        f"{np.mean(maximum_queues):.2f}"
    )

    print(
        f"Maximum observed queue: "
        f"{max(maximum_queues)}"
    )

    print(
        f"Average switches: "
        f"{np.mean(total_switches):.2f}"
    )

    env.close()


evaluate("Fixed-time")
evaluate("Q-Learning")
evaluate("SARSA")
