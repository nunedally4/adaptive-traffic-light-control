
import numpy as np

from env import TrafficLightEnv
from baseline import FixedTimeController


Q_learning = np.load(
    "models/q_learning_asymmetric.npy"
)

Q_sarsa = np.load(
    "models/sarsa_asymmetric.npy"
)


def evaluate(algorithm, episodes=100):

    env = TrafficLightEnv(
        lambda_ns=1.2,
        lambda_ew=0.4,
        switch_cost=2.0
    )

    controller = FixedTimeController(
        green_duration=10
    )

    rewards = []
    average_queues = []
    maximum_queues = []
    total_switches = []

    ns_queues = []
    ew_queues = []

    ns_green_percentages = []
    ew_green_percentages = []
    yellow_percentages = []

    for episode in range(episodes):

        state, info = env.reset(
            seed=30000 + episode
        )

        controller.reset()

        total_reward = 0
        queues = []
        switches = 0

        episode_ns = []
        episode_ew = []

        ns_green = 0
        ew_green = 0
        yellow_time = 0

        for step in range(env.max_steps):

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

            # Count switches and traffic light time

            if state[3] > 0:

                yellow_time += 1

            elif action == 1:

                switches += 1
                yellow_time += 1

            elif state[2] == 0:

                ns_green += 1

            else:

                ew_green += 1

            # Execute action

            state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward

            queues.append(
                int(state[0] + state[1])
            )

            episode_ns.append(int(state[0]))
            episode_ew.append(int(state[1]))

            if terminated or truncated:
                break

        rewards.append(total_reward)

        average_queues.append(np.mean(queues))
        maximum_queues.append(max(queues))
        total_switches.append(switches)

        ns_queues.append(np.mean(episode_ns))
        ew_queues.append(np.mean(episode_ew))

        steps = len(queues)

        ns_green_percentages.append(
            100 * ns_green / steps
        )

        ew_green_percentages.append(
            100 * ew_green / steps
        )

        yellow_percentages.append(
            100 * yellow_time / steps
        )

    print("\n" + algorithm)
    print("-" * 50)

    print(f"Episodes: {episodes}")

    print(
        f"Average total reward: {np.mean(rewards):.2f}"
    )

    print(
        f"Reward std: {np.std(rewards):.2f}"
    )

    print(
        f"Average queue: {np.mean(average_queues):.2f}"
    )

    print(
        f"Average NS queue: {np.mean(ns_queues):.2f}"
    )

    print(
        f"Average EW queue: {np.mean(ew_queues):.2f}"
    )

    print(
        f"Average maximum queue: {np.mean(maximum_queues):.2f}"
    )

    print(
        f"Maximum observed queue: {max(maximum_queues)}"
    )

    print(
        f"Average switches: {np.mean(total_switches):.2f}"
    )

    print(
        f"NS green time: {np.mean(ns_green_percentages):.2f}%"
    )

    print(
        f"EW green time: {np.mean(ew_green_percentages):.2f}%"
    )

    print(
        f"Yellow time: {np.mean(yellow_percentages):.2f}%"
    )

    env.close()


if __name__ == "__main__":

    evaluate("Fixed-time")
    evaluate("Q-Learning")
    evaluate("SARSA")
