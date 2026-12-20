class FixedTimeController:

    def __init__(self, green_duration=10):
        self.green_duration = green_duration
        self.green_counter = 0

    def reset(self):
        self.green_counter = 0

    def select_action(self, state):

        q_ns, q_ew, phase, yellow = state

        if yellow > 0:
            return 0

        if self.green_counter >= self.green_duration:
            self.green_counter = 0
            return 1

        self.green_counter += 1

        return 0