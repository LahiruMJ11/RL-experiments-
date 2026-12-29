"""A normalizer that slowly forgets: only about the last 100,000 steps count."""
import step1_six_boxes                                      # makes stage3 importable
import ppo

WINDOW = 100_000


class Forgetting(ppo.Normalizer):
    def learn(self, s):
        self.count = self.count.clamp(max=WINDOW - len(s))  # old data never weighs more than this
        super().learn(s)
