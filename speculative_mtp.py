"""Configuration and acceptance model for MTP speculative decoding."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MTPConfig:
    guesses: int = 0
    accept_prob: float = 1.0

    @classmethod
    def from_project_param(cls, project_param):
        params = project_param.get("mtp", {})
        if not isinstance(params, dict):
            raise ValueError("project_param.mtp must be a mapping")
        unknown_keys = params.keys() - {"guesses", "accept_prob"}
        if unknown_keys:
            names = ", ".join(sorted(map(str, unknown_keys)))
            raise ValueError(f"Unknown MTP parameters: {names}")

        guesses = params.get("guesses", 0)
        if type(guesses) is not int or guesses < 0:
            raise ValueError("project_param.mtp.guesses must be a nonnegative integer")
        accept_prob = params.get("accept_prob", 1.0 if guesses == 0 else None)
        if type(accept_prob) not in (int, float) or not 0 <= accept_prob <= 1:
            raise ValueError("project_param.mtp.accept_prob must be between 0 and 1")
        return cls(guesses=guesses, accept_prob=float(accept_prob))

    def tokens_per_round(self, guesses: int) -> float:
        return sum(self.accept_prob ** prefix for prefix in range(guesses + 1))

    def round_visits(self, output_tokens: int) -> list[float]:
        """Return the probability of starting a round after each output prefix."""
        reach = [0.0] * (output_tokens + 1)
        reach[0] = 1.0
        reject_prob = 1.0 - self.accept_prob
        for prefix in range(output_tokens):
            depth = min(self.guesses, output_tokens - prefix - 1)
            prob = reach[prefix]
            # On the first rejection, emit the accepted prefix and a correction.
            for emitted in range(1, depth + 1):
                reach[prefix + emitted] += prob * reject_prob
                prob *= self.accept_prob
            # If all guesses are accepted, the verifier also emits a bonus token.
            reach[prefix + depth + 1] += prob
        return reach[:-1]
