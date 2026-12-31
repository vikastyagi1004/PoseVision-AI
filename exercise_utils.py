class ExerciseCounter:

    def __init__(self):
        self.count = 0
        self.stage = None

    def bicep_curl(self, angle):
        if angle > 160:
            self.stage = "down"

        elif angle < 40 and self.stage == "down":
            self.stage = "up"
            self.count += 1

        return self.count, self.stage

    def squat(self, angle):
        if angle > 160:
            if self.stage == "down":
                self.count += 1

            self.stage = "standing"

        elif angle < 90 and self.stage == "standing":
            self.stage = "down"

        return self.count, self.stage

    def pushup(self, angle):
        if angle > 160:
            if self.stage == "down":
                self.count += 1

            self.stage = "up"

        elif angle < 90 and self.stage == "up":
            self.stage = "down"

        return self.count, self.stage

    def reset(self):
        self.count = 0
        self.stage = None