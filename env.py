
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class TrafficLightEnv(gym.Env):

    def __init__(
        self,
        max_queue=20,
        lambda_ns=0.8,
        lambda_ew=0.4,
        service_rate=2,
        yellow_steps=2,
        switch_cost=2.0,
        max_steps=300
    ):
        super().__init__()

        self.max_queue = max_queue
        self.lambda_ns = lambda_ns
        self.lambda_ew = lambda_ew
        self.service_rate = service_rate
        self.yellow_steps = yellow_steps
        self.switch_cost = switch_cost
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(2)

        self.observation_space = spaces.MultiDiscrete([
            max_queue + 1,
            max_queue + 1,
            2,
            yellow_steps + 1
        ])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.q_NS = int(self.np_random.integers(2, 6))
        self.q_EW = int(self.np_random.integers(2, 6))

        self.phase = 0
        self.yellow = 0
        self.current_step = 0

        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([
            self.q_NS,
            self.q_EW,
            self.phase,
            self.yellow
        ], dtype=np.int64)

    def step(self, action):

        self.current_step += 1

        # Generate new cars
        arrivals_ns = self.np_random.poisson(self.lambda_ns)
        arrivals_ew = self.np_random.poisson(self.lambda_ew)

        # Update queues
        self.q_NS = min(
            self.max_queue,
            self.q_NS + arrivals_ns
        )

        self.q_EW = min(
            self.max_queue,
            self.q_EW + arrivals_ew
        )

        penalty = 0.0

        # Yellow phase
        if self.yellow > 0:
            self.yellow -= 1

        # Switch traffic light
        elif action == 1:
            self.phase = 1 - self.phase
            self.yellow = self.yellow_steps - 1
            penalty = self.switch_cost

        # Keep current phase
        else:
            if self.phase == 0:
                self.q_NS = max(
                    0,
                    self.q_NS - self.service_rate
                )
            else:
                self.q_EW = max(
                    0,
                    self.q_EW - self.service_rate
                )

        # Calculate reward
        reward = -float(
            self.q_NS ** 2 + self.q_EW ** 2
        ) - penalty

        # Episode ending conditions
        terminated = False
        truncated = self.current_step >= self.max_steps

        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            {}
        )
