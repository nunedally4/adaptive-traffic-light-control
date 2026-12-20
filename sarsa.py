
import os
import numpy as np
from env import TrafficLightEnv


env = TrafficLightEnv()

# Hyperparameters
alpha = 0.1
gamma = 0.95

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

episodes = 20000

rng = np.random.default_rng(42)

# Create Q-table
Q = np.zeros(
    tuple(env.observation_space.nvec)
    + (env.action_space.n,)
)

episode_rewards = []


# Epsilon-Greedy
def select_action(state, epsilon):

    if rng.random() < epsilon:
        return int(
            rng.integers(env.action_space.n)
        )

    return int(np.argmax(Q[state]))


# SARSA training
for episode in range(episodes):

    state, info = env.reset(seed=42 + episode)
    state = tuple(state)

    action = select_action(state, epsilon)

    total_reward = 0

    for step in range(env.max_steps):

        next_state, reward, terminated, truncated, info = env.step(action)

        next_state = tuple(next_state)

        # SARSA target
        if terminated:
            target = reward
        else:
            next_action = select_action(
                next_state, epsilon
            )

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


# Save model and rewards
os.makedirs("models", exist_ok=True)

np.save("models/sarsa.npy", Q)

np.save(
    "models/sarsa_rewards.npy",
    episode_rewards
)

env.close()

print("SARSA training completed!")
print("SARSA model saved.")
