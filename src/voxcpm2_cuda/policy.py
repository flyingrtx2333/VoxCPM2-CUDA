"""Conservative cache routing for upstream's isolated reference mode."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    short_length: int = 1024
    steps: tuple[int, ...] = (7, 12, 14)
    guidance: tuple[float, ...] = (1.84, 2.05)

    def __post_init__(self):
        if self.short_length <= 0 or not 1 <= len(self.steps) * len(self.guidance) <= 8:
            raise ValueError("Require a positive cache length and 1–8 graph profiles")

    def route(self, *, tokens, frames, limit, steps, cfg, full_length):
        # ref_start + reference frames + ref_end + text + audio_start + generated frames
        if min(tokens, frames, limit) < 1:
            raise ValueError("Empty reference, text or generation budget")
        required = frames + tokens + 3 + limit
        if required > full_length:
            raise ValueError("Input and generation budget exceed the model context")
        if required > self.short_length:
            return "eager-long"
        if steps not in self.steps or cfg not in self.guidance:
            return "eager-custom"
        return "graph"
