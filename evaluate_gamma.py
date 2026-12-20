
import numpy as np
from env import TrafficLightEnv

EPISODES = 100

MODELS = [
    ("Q-Learning", 0.2, "models/q_learning_gamma_0_2.npy"),
    ("Q-Learning", 0.95, "models/q_learning_gamma_0_95.npy"),
    ("SARSA", 0.2, "models/sarsa_gamma_0_2.npy"),
    ("SARSA", 0.95, "models/sarsa_gamma_0_95.npy"),
]


def evaluate_model(model_path):
    Q = np.load(model_path)

    env = TrafficLightEnv(
        lambda_ns=1.2,
        lambda_ew=0.4,
        switch_cost=2.0
    )

    rewards = []
    queues = []
    ns_queues = []
    ew_queues = []
    max_queues = []
    switches_list = []

    total_ns_green = 0
    total_ew_green = 0
    total_yellow = 0

    for episode in range(EPISODES):
        state, info = env.reset(seed=30000 + episode)

        total_reward = 0
        total_queue = 0
        total_ns = 0
        total_ew = 0
        maximum_queue = 0
        switches = 0

        ns_green = 0
        ew_green = 0
        yellow = 0

        for step in range(env.max_steps):
            state_tuple = tuple(state)

            # Գործում ենք սովորած քաղաքականությամբ՝ առանց exploration-ի
            action = int(np.argmax(Q[state_tuple]))

            # Հաշվում ենք լուսացույցի վիճակը
            if state[3] > 0:
                yellow += 1
            elif action == 1:
                switches += 1
                yellow += 1
            elif state[2] == 0:
                ns_green += 1
            else:
                ew_green += 1

            next_state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward

            current_queue = next_state[0] + next_state[1]

            total_queue += current_queue
            total_ns += next_state[0]
            total_ew += next_state[1]

            maximum_queue = max(maximum_queue, current_queue)

            state = next_state

            if terminated or truncated:
                break

        rewards.append(total_reward)
        queues.append(total_queue / env.max_steps)
        ns_queues.append(total_ns / env.max_steps)
        ew_queues.append(total_ew / env.max_steps)
        max_queues.append(maximum_queue)
        switches_list.append(switches)

        total_ns_green += ns_green
        total_ew_green += ew_green
        total_yellow += yellow

    total_steps = total_ns_green + total_ew_green + total_yellow

    return {
        "reward": np.mean(rewards),
        "reward_std": np.std(rewards),
        "queue": np.mean(queues),
        "ns_queue": np.mean(ns_queues),
        "ew_queue": np.mean(ew_queues),
        "max_queue": np.mean(max_queues),
        "max_observed": max(max_queues),
        "switches": np.mean(switches_list),
        "ns_green": 100 * total_ns_green / total_steps,
        "ew_green": 100 * total_ew_green / total_steps,
        "yellow": 100 * total_yellow / total_steps,
    }


print("\n" + "=" * 75)
print("GAMMA EVALUATION")
print("Evaluation episodes:", EPISODES)
print("Lambda NS: 1.2 | Lambda EW: 0.4")
print("Evaluation switch cost: 2.0")
print("=" * 75)

results = []

for algorithm, gamma, model_path in MODELS:
    print(f"\nEvaluating {algorithm} | Gamma = {gamma}")

    metrics = evaluate_model(model_path)
    results.append((algorithm, gamma, metrics))

    print(f"Average reward:        {metrics['reward']:.2f}")
    print(f"Reward std:            {metrics['reward_std']:.2f}")
    print(f"Average queue:         {metrics['queue']:.2f}")
    print(f"Average NS queue:      {metrics['ns_queue']:.2f}")
    print(f"Average EW queue:      {metrics['ew_queue']:.2f}")
    print(f"Average maximum queue: {metrics['max_queue']:.2f}")
    print(f"Maximum observed:      {metrics['max_observed']}")
    print(f"Average switches:      {metrics['switches']:.2f}")
    print(f"NS green time:         {metrics['ns_green']:.2f}%")
    print(f"EW green time:         {metrics['ew_green']:.2f}%")
    print(f"Yellow time:           {metrics['yellow']:.2f}%")


print("\n" + "=" * 75)
print("FINAL GAMMA COMPARISON")
print("=" * 75)

print(
    f"{'Algorithm':<12} {'Gamma':<8} "
    f"{'Reward':<14} {'Queue':<10} {'Switches':<10}"
)

for algorithm, gamma, metrics in results:
    print(
        f"{algorithm:<12} {gamma:<8} "
        f"{metrics['reward']:<14.2f} "
        f"{metrics['queue']:<10.2f} "
        f"{metrics['switches']:<10.2f}"
    )

print("\nGamma evaluation completed!")
