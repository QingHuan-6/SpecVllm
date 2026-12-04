from dataclasses import dataclass, field


@dataclass(slots=True)
class DraftOption:
    observations: int = 0
    time_per_request: float = 0.0
    emitted_per_request: float = 1.0
    proposal_coverage: dict[int, float] = field(default_factory=dict)

    def observe(self, elapsed: float, emitted: int, batch_size: int, coverage: dict[int, float], alpha: float):
        weight = 1.0 if self.observations == 0 else alpha
        self.time_per_request += weight * (elapsed / batch_size - self.time_per_request)
        self.emitted_per_request += weight * (emitted / batch_size - self.emitted_per_request)
        for position, fraction in coverage.items():
            old = self.proposal_coverage.get(position, fraction)
            self.proposal_coverage[position] = old + weight * (fraction - old)
        self.observations += 1

    def estimated_seconds_per_token(self, accepted_prefix: dict[int, float]) -> float:
        accepted = sum(fraction * accepted_prefix.get(position, 0.0) for position, fraction in self.proposal_coverage.items())
        expected_emitted = min(self.emitted_per_request, 1 + accepted)
        return self.time_per_request / expected_emitted


@dataclass(slots=True)
class ShapeProfile:
    steps: int = 0
    next_probe: int = 0
    options: dict[int, DraftOption] = field(default_factory=dict)
    accepted_prefix: dict[int, float] = field(default_factory=dict)


class AdaptiveDraftPolicy:
    def __init__(self, max_draft: int, *, probe_interval: int = 16, alpha: float = 0.2):
        self.options = sorted({0, max_draft, *(length for length in (1, 2, 4, 8) if length <= max_draft)})
        self.probe_interval = probe_interval
        self.alpha = alpha
        self.profiles: dict[tuple[int, int], ShapeProfile] = {}

    def profile(self, batch_size: int, context_length: int) -> ShapeProfile:
        batch_bin = (batch_size - 1).bit_length()
        context_bin = max(0, (context_length - 1).bit_length() - 9) // 2
        return self.profiles.setdefault((batch_bin, context_bin), ShapeProfile())

    def choose(self, profile: ShapeProfile, max_draft: int) -> int:
        choices = [length for length in self.options if length <= max_draft]
        profile.steps += 1
        for length in choices:
            if length not in profile.options:
                return length
        if len(choices) > 1 and profile.steps % self.probe_interval == 0:
            length = choices[profile.next_probe % len(choices)]
            profile.next_probe += 1
            return length
        return min(
            choices,
            key=lambda length: profile.options[length].estimated_seconds_per_token(profile.accepted_prefix),
        )

    def observe(
        self,
        profile: ShapeProfile,
        length: int,
        elapsed: float,
        emitted: int,
        batch_size: int,
        verified: list[tuple[int, int]],
    ):
        coverage = {}
        # 记录从起点连续接受 i 个候选的概率。每轮实际提交长度还包含补发 token。
        for position in range(1, length + 1):
            attempts = [accepted >= position for proposed, accepted in verified if proposed >= position]
            coverage[position] = len(attempts) / batch_size
            if attempts:
                measured = sum(attempts) / len(attempts)
                old = profile.accepted_prefix.get(position, measured)
                profile.accepted_prefix[position] = old + self.alpha * (measured - old)
        option = profile.options.setdefault(length, DraftOption())
        option.observe(elapsed, emitted, batch_size, coverage, self.alpha)
