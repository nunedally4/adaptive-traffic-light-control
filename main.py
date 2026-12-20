from env import TrafficLightEnv
from baseline import FixedTimeController
import numpy as np

env = TrafficLightEnv()
controller = FixedTimeController(green_duration=10)

state, info = env.reset(seed=42)
controller.reset()

total_reward = 0
queues = []
switches = 0

for step in range(300):

    action = controller.select_action(state)

    if action == 1 and state[3] == 0:
        switches += 1

    state, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    queues.append(int(state[0] + state[1]))

    if terminated or truncated:
        break

print("FIXED-TIME CONTROLLER")
print("-" * 50)

print("Total reward:", total_reward)
print("Average reward:", total_reward / len(queues))
print("Average queue:", np.mean(queues))
print("Maximum queue:", max(queues))
print("Total switches:", switches)
print("Total steps:", len(queues))