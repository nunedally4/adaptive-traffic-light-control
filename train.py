import numpy as np
from env import TrafficLightEnv
import os
env = TrafficLightEnv()

alpha = 0.1
gamma = 0.95

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

episodes = 20000

Q = np.zeros(
    tuple(env.observation_space.nvec)
    + (env.action_space.n,)
)

print("Q-table shape:", Q.shape)
print("Total Q-values:", Q.size)


rng = np.random.default_rng(42)

episode_rewards = []

for episode in range(episodes):

    state, info = env.reset(seed=42 + episode)
    state = tuple(state)

    total_reward = 0

    for step in range(env.max_steps):

        # Epsilon-Greedy
        if rng.random() < epsilon:
            action = int(rng.integers(env.action_space.n))
        else:
            action = int(np.argmax(Q[state]))

        # Perform action
        next_state, reward, terminated, truncated, info = env.step(action)

        next_state = tuple(next_state)

        # Calculate TD target
        if terminated:
            target = reward
        else:
            target = reward + gamma * np.max(Q[next_state])

        # Q-Learning update
        Q[state + (action,)] += alpha * (
            target - Q[state + (action,)]
        )

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    # Save episode reward
    episode_rewards.append(total_reward)

    # Epsilon decay
    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

    # Print training progress
    if (episode + 1) % 1000 == 0:

        avg_reward = np.mean(episode_rewards[-100:])

        print(
            f"Episode: {episode + 1}/{episodes} | "
            f"Average Reward: {avg_reward:.2f} | "
            f"Epsilon: {epsilon:.4f}"
        )

# Save trained model
os.makedirs("models", exist_ok=True)

np.save("models/q_learning.npy", Q)

np.save(
    "models/q_learning_rewards.npy",
    episode_rewards
)

print("Training completed!")
print("Q-Learning model saved.")
