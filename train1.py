
import numpy as np
from env import TrafficLightEnv


def train(
    algorithm="Q-Learning",
    episodes=20000,
    alpha=0.1,
    gamma=0.95,
    epsilon=1.0,
    epsilon_min=0.05,
    epsilon_decay=0.9995,
    lambda_ns=0.8,
    lambda_ew=0.4,
    switch_cost=2.0,
    seed=42
):

    if algorithm not in ("Q-Learning", "SARSA"):
        raise ValueError("Unknown algorithm")

    # Create environment
    env = TrafficLightEnv(
        lambda_ns=lambda_ns,
        lambda_ew=lambda_ew,
        switch_cost=switch_cost
    )

    rng = np.random.default_rng(seed)

    # Create Q-table
    Q = np.zeros(
        tuple(env.observation_space.nvec)
        + (env.action_space.n,)
    )

    episode_rewards = []

    # Epsilon-Greedy
    def select_action(state):

        if rng.random() < epsilon:
            return int(
                rng.integers(env.action_space.n)
            )

        return int(np.argmax(Q[state]))

    print("\nAlgorithm:", algorithm)
    print("Gamma:", gamma)
    print("Switch cost:", switch_cost)
    print("Lambda NS:", lambda_ns)
    print("Lambda EW:", lambda_ew)
    print("Seed:", seed)

    # Training loop
    for episode in range(episodes):

        state, info = env.reset(
        seed=seed * 100000 + episode
        )

        state = tuple(state)

        total_reward = 0

        if algorithm == "SARSA":
            action = select_action(state)

        for step in range(env.max_steps):

            if algorithm == "Q-Learning":
                action = select_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)

            next_state = tuple(next_state)

            # Calculate target
            if terminated:

                target = reward

            elif algorithm == "Q-Learning":

                target = (
                    reward
                    + gamma * np.max(Q[next_state])
                )

            elif algorithm == "SARSA":

                next_action = select_action(next_state)

                target = (
                    reward
                    + gamma * Q[next_state + (next_action,)]
                )

            # Update Q-value
            Q[state + (action,)] += alpha * (
                target - Q[state + (action,)]
            )

            total_reward += reward

            if terminated or truncated:
                break

            state = next_state

            if algorithm == "SARSA":
                action = next_action

        episode_rewards.append(total_reward)

        epsilon = max(
            epsilon_min,
            epsilon * epsilon_decay
        )

        if (episode + 1) % 1000 == 0:

            avg_reward = np.mean(
                episode_rewards[-100:]
            )

            print(
                f"Episode: {episode + 1}/{episodes} | "
                f"Average Reward: {avg_reward:.2f} | "
                f"Epsilon: {epsilon:.4f}"
            )

    env.close()

    return Q, np.array(episode_rewards)


if __name__ == "__main__":

    Q1, rewards1 = train(
        algorithm="Q-Learning",
        episodes=1000
    )

    Q2, rewards2 = train(
        algorithm="SARSA",
        episodes=1000
    )

    print("\nTEST COMPLETED")
    print("Q-Learning shape:", Q1.shape)
    print("SARSA shape:", Q2.shape)
    print("Q-Learning episodes:", len(rewards1))
    print("SARSA episodes:", len(rewards2))
