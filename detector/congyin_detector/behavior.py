from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

from .protocol import EventMessage


@dataclass(frozen=True, slots=True)
class Observation:
    timestamp: float
    person_present: bool
    phone_near_hand: bool = False
    head_down: bool = False
    phone_strong: bool = False
    phone_weak: bool = False
    lying_pose: bool = False
    confidence: float = 0.0
    phone_body_overlap: bool = False
    phone_overlap_confidence: float | None = None
    phone_strong_confidence: float | None = None
    phone_weak_confidence: float | None = None
    lying_confidence: float | None = None


def _confidence_or_fallback(value: float | None, fallback: float) -> float:
    return fallback if value is None else value


def merge_observations(observations: list[Observation], timestamp: float) -> Observation:
    """合并同一时刻的多摄像头观察；组合行为必须在同一路画面内成立。"""
    if not observations:
        return Observation(timestamp=timestamp, person_present=False)
    def strong_for(item: Observation) -> bool:
        return item.phone_strong or (item.phone_near_hand and item.head_down)

    def phone_evidence_for(item: Observation) -> bool:
        return item.phone_body_overlap or strong_for(item) or item.phone_weak

    phone_strong = any(strong_for(item) for item in observations)
    phone_weak = any(item.phone_weak for item in observations)
    phone_body_overlap = any(item.phone_body_overlap for item in observations)
    lying_hit = any(observation.lying_pose for observation in observations)
    phone_overlap_confidence = max(
        (
            _confidence_or_fallback(
                observation.phone_overlap_confidence,
                observation.confidence,
            )
            for observation in observations
            if observation.phone_body_overlap
        ),
        default=None,
    )
    phone_strong_confidence = max(
        (
            _confidence_or_fallback(
                observation.phone_strong_confidence,
                observation.confidence,
            )
            for observation in observations
            if strong_for(observation)
        ),
        default=None,
    )
    phone_weak_confidence = max(
        (
            _confidence_or_fallback(
                observation.phone_weak_confidence,
                observation.confidence,
            )
            for observation in observations
            if observation.phone_weak
        ),
        default=None,
    )
    lying_confidence = max(
        (
            _confidence_or_fallback(
                observation.lying_confidence,
                observation.confidence,
            )
            for observation in observations
            if observation.lying_pose
        ),
        default=None,
    )
    relevant_confidences = [
        observation.confidence
        for observation in observations
        if observation.person_present
        or phone_evidence_for(observation)
        or observation.lying_pose
    ]
    return Observation(
        timestamp=timestamp,
        person_present=any(observation.person_present for observation in observations),
        phone_near_hand=any(
            item.phone_near_hand and (strong_for(item) or item.phone_weak)
            for item in observations
        ),
        head_down=any(item.head_down and strong_for(item) for item in observations),
        phone_strong=phone_strong,
        phone_weak=phone_weak,
        lying_pose=lying_hit,
        confidence=max(relevant_confidences, default=0.0),
        phone_body_overlap=phone_body_overlap,
        phone_overlap_confidence=phone_overlap_confidence,
        phone_strong_confidence=phone_strong_confidence,
        phone_weak_confidence=phone_weak_confidence,
        lying_confidence=lying_confidence,
    )


@dataclass(frozen=True, slots=True)
class BehaviorRule:
    name: str
    duration_sec: float
    vote_ratio: float
    cooldown_sec: float


class TemporalRule:
    """按时间窗投票，并在条件恢复前只触发一次。"""

    MAX_SAMPLE_GAP_SEC = 5.0

    def __init__(self, rule: BehaviorRule) -> None:
        self.rule = rule
        self._samples: deque[tuple[float, bool, float]] = deque()
        self._latched = False
        self._last_emitted = float("-inf")

    def reset(self) -> None:
        self._samples.clear()
        self._latched = False

    def update(self, now: float, hit: bool, confidence: float) -> EventMessage | None:
        if self._samples:
            gap = now - self._samples[-1][0]
            if gap < 0 or gap > self.MAX_SAMPLE_GAP_SEC:
                self.reset()
        self._samples.append((now, hit, confidence))
        cutoff = now - self.rule.duration_sec
        # 保留 cutoff 之前紧邻窗口的一个样本，作为时间边界。若把它也删掉，
        # 非整除采样间隔下剩余样本的跨度会永远小于 duration_sec。
        while len(self._samples) > 1 and self._samples[1][0] <= cutoff:
            self._samples.popleft()

        if not hit:
            recent = list(self._samples)[-3:]
            if recent and all(not sample[1] for sample in recent):
                self._latched = False

        if self._latched or now - self._last_emitted < self.rule.cooldown_sec:
            return None
        if len(self._samples) < 2:
            return None

        covered = self._samples[-1][0] - self._samples[0][0]
        if covered < self.rule.duration_sec:
            return None

        hits = [sample for sample in self._samples if sample[1]]
        ratio = len(hits) / len(self._samples)
        if ratio < self.rule.vote_ratio or not hit:
            return None

        self._latched = True
        self._last_emitted = now
        duration = now - next((sample[0] for sample in self._samples if sample[1]), now)
        mean_confidence = sum(sample[2] for sample in hits) / len(hits)
        return EventMessage(
            behavior=self.rule.name,
            confidence=round(mean_confidence, 3),
            duration_sec=round(max(duration, self.rule.duration_sec), 1),
        )


@dataclass(frozen=True, slots=True)
class PhoneWindowProgress:
    elapsed_sec: float
    duration_sec: float
    vote_ratio: float
    required_vote_ratio: float


@dataclass(frozen=True, slots=True)
class PhoneRuleProgress:
    overlap: PhoneWindowProgress
    strong: PhoneWindowProgress
    weak: PhoneWindowProgress
    latched: bool


class PhoneTemporalRule:
    """Three phone evidence windows share one latch and cooldown."""

    MAX_SAMPLE_GAP_SEC = 5.0

    def __init__(
        self,
        overlap_duration_sec: float,
        overlap_vote_ratio: float,
        strong_duration_sec: float,
        strong_vote_ratio: float,
        weak_duration_sec: float,
        weak_vote_ratio: float,
        cooldown_sec: float,
    ) -> None:
        self.overlap_duration_sec = overlap_duration_sec
        self.overlap_vote_ratio = overlap_vote_ratio
        self.strong_duration_sec = strong_duration_sec
        self.strong_vote_ratio = strong_vote_ratio
        self.weak_duration_sec = weak_duration_sec
        self.weak_vote_ratio = weak_vote_ratio
        self.cooldown_sec = cooldown_sec
        self._overlap_samples: deque[tuple[float, bool, float]] = deque()
        self._strong_samples: deque[tuple[float, bool, float]] = deque()
        self._weak_samples: deque[tuple[float, bool, float]] = deque()
        self._negative_streak = 0
        self._latched = False
        self._last_emitted = float("-inf")

    def reset(self) -> None:
        self._overlap_samples.clear()
        self._strong_samples.clear()
        self._weak_samples.clear()
        self._negative_streak = 0
        self._latched = False

    def progress(self) -> PhoneRuleProgress:
        return PhoneRuleProgress(
            overlap=self._progress_for(
                self._overlap_samples,
                self.overlap_duration_sec,
                self.overlap_vote_ratio,
            ),
            strong=self._progress_for(
                self._strong_samples,
                self.strong_duration_sec,
                self.strong_vote_ratio,
            ),
            weak=self._progress_for(
                self._weak_samples,
                self.weak_duration_sec,
                self.weak_vote_ratio,
            ),
            latched=self._latched,
        )

    def update(
        self,
        now: float,
        overlap: bool,
        strong: bool,
        weak: bool,
        overlap_confidence: float,
        strong_confidence: float,
        weak_confidence: float,
    ) -> EventMessage | None:
        if self._overlap_samples:
            gap = now - self._overlap_samples[-1][0]
            if gap < 0 or gap > self.MAX_SAMPLE_GAP_SEC:
                self.reset()
            elif gap > self.overlap_duration_sec:
                self._overlap_samples.clear()

        combined = strong or weak
        combined_confidence = max(
            strong_confidence if strong else 0.0,
            weak_confidence if weak else 0.0,
        )
        self._overlap_samples.append((now, overlap, overlap_confidence))
        self._strong_samples.append((now, strong, strong_confidence))
        self._weak_samples.append((now, combined, combined_confidence))
        self._prune(self._overlap_samples, now - self.overlap_duration_sec)
        self._prune(self._strong_samples, now - self.strong_duration_sec)
        self._prune(self._weak_samples, now - self.weak_duration_sec)

        if overlap or strong or weak:
            self._negative_streak = 0
        else:
            self._negative_streak += 1
        if self._negative_streak >= 3:
            self._overlap_samples.clear()
            self._strong_samples.clear()
            self._weak_samples.clear()
            self._negative_streak = 0
            self._latched = False
            return None

        if self._latched or now - self._last_emitted < self.cooldown_sec:
            return None

        matched = self._window_hits(
            self._overlap_samples,
            self.overlap_duration_sec,
            self.overlap_vote_ratio,
            overlap,
        )
        duration = self.overlap_duration_sec
        if matched is None:
            matched = self._window_hits(
                self._strong_samples,
                self.strong_duration_sec,
                self.strong_vote_ratio,
                strong,
            )
            duration = self.strong_duration_sec
        if matched is None:
            matched = self._window_hits(
                self._weak_samples,
                self.weak_duration_sec,
                self.weak_vote_ratio,
                combined,
            )
            duration = self.weak_duration_sec
        if matched is None:
            return None

        self._latched = True
        self._last_emitted = now
        mean_confidence = sum(sample[2] for sample in matched) / len(matched)
        first_hit_at = next(sample[0] for sample in matched if sample[1])
        return EventMessage(
            behavior="phone",
            confidence=round(mean_confidence, 3),
            duration_sec=round(max(now - first_hit_at, duration), 1),
        )

    @staticmethod
    def _prune(
        samples: deque[tuple[float, bool, float]], cutoff: float
    ) -> None:
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()

    @staticmethod
    def _window_hits(
        samples: deque[tuple[float, bool, float]],
        duration_sec: float,
        vote_ratio: float,
        current_hit: bool,
    ) -> list[tuple[float, bool, float]] | None:
        if len(samples) < 2 or not current_hit:
            return None
        if samples[-1][0] - samples[0][0] < duration_sec:
            return None
        hits = [sample for sample in samples if sample[1]]
        if len(hits) / len(samples) < vote_ratio:
            return None
        return hits

    @staticmethod
    def _progress_for(
        samples: deque[tuple[float, bool, float]],
        duration_sec: float,
        required_vote_ratio: float,
    ) -> PhoneWindowProgress:
        if not samples:
            return PhoneWindowProgress(0.0, duration_sec, 0.0, required_vote_ratio)
        elapsed = min(duration_sec, max(0.0, samples[-1][0] - samples[0][0]))
        hits = sum(1 for _timestamp, hit, _confidence in samples if hit)
        return PhoneWindowProgress(
            elapsed_sec=elapsed,
            duration_sec=duration_sec,
            vote_ratio=hits / len(samples),
            required_vote_ratio=required_vote_ratio,
        )


@dataclass(frozen=True, slots=True)
class EngineOutput:
    events: tuple[EventMessage, ...]
    state_changed: bool
    state: str
    state_since_sec: float


class BehaviorEngine:
    def __init__(
        self,
        enabled: Iterable[str],
        phone_sec: float,
        phone_strong_vote_ratio: float,
        phone_weak_sec: float,
        phone_weak_vote_ratio: float,
        lying_sec: float,
        away_sec: float,
        sit_too_long_sec: float,
        vote_ratio: float,
        cooldown_sec: float,
        pomodoro_enabled: bool = True,
        focus_sec: float = 3000,
        rest_sec: float = 600,
        pause_during_rest: bool = True,
        phone_overlap_sec: float = 2,
        phone_overlap_vote_ratio: float = 0.8,
    ) -> None:
        self.enabled = set(enabled)
        self._phone_rule = PhoneTemporalRule(
            overlap_duration_sec=phone_overlap_sec,
            overlap_vote_ratio=phone_overlap_vote_ratio,
            strong_duration_sec=phone_sec,
            strong_vote_ratio=phone_strong_vote_ratio,
            weak_duration_sec=phone_weak_sec,
            weak_vote_ratio=phone_weak_vote_ratio,
            cooldown_sec=cooldown_sec,
        )
        self._rules = {
            name: TemporalRule(BehaviorRule(name, duration, vote_ratio, cooldown_sec))
            for name, duration in {
                "lying": lying_sec,
                "away": away_sec,
            }.items()
        }
        self.sit_too_long_sec = sit_too_long_sec
        self.away_reset_sec = away_sec
        self.cooldown_sec = cooldown_sec
        self.pomodoro_enabled = pomodoro_enabled
        self.focus_sec = focus_sec
        self.rest_sec = rest_sec
        self.pause_during_rest = pause_during_rest
        self.state = "focus"
        self._phase_started: float | None = None
        self._muted_until = 0.0
        self._focused_accumulated = 0.0
        self._last_observation_at: float | None = None
        self._last_focus_hit = False
        self._away_since: float | None = None
        self._sit_event_sent = False

    def mute(self, now: float, minutes: float) -> None:
        self._muted_until = max(self._muted_until, now + max(0.0, minutes) * 60)

    def mark_unavailable(self) -> None:
        """摄像头/推理不可用时清除连续判定，不把空档算进行为时长。"""
        for rule in self._rules.values():
            rule.reset()
        self.reset_phone_evidence()
        self._last_observation_at = None
        self._last_focus_hit = False
        self._away_since = None

    def reset_phone_evidence(self) -> None:
        """摄像头拓扑变化时只清空跨帧手机证据。"""
        self._phone_rule.reset()

    @property
    def phone_progress(self) -> PhoneRuleProgress:
        return self._phone_rule.progress()

    def apply_thresholds(self, thresholds: dict[str, float]) -> dict[str, float]:
        applied: dict[str, float] = {}
        phone_duration_attributes = {
            "phone_overlap_sec": "overlap_duration_sec",
            "phone_sec": "strong_duration_sec",
            "phone_weak_sec": "weak_duration_sec",
        }
        for key, value in thresholds.items():
            if key in phone_duration_attributes and value > 0:
                setattr(
                    self._phone_rule,
                    phone_duration_attributes[key],
                    float(value),
                )
                self._phone_rule.reset()
                applied[key] = float(value)
                continue
            if key == "sit_too_long_sec" and value > 0:
                self.sit_too_long_sec = float(value)
                applied[key] = float(value)
                continue
            if key.endswith("_sec"):
                name = key.removesuffix("_sec")
                if name in self._rules and value > 0:
                    old = self._rules[name].rule
                    self._rules[name] = TemporalRule(
                        BehaviorRule(name, float(value), old.vote_ratio, old.cooldown_sec)
                    )
                    applied[key] = float(value)
        return applied

    def set_enabled(self, enabled: Iterable[str]) -> list[str]:
        allowed = set(self._rules) | {"phone", "sit_too_long"}
        self.enabled = set(enabled) & allowed
        return sorted(self.enabled)

    def _advance_phase(self, now: float) -> bool:
        if self._phase_started is None:
            self._phase_started = now
            return True
        if not self.pomodoro_enabled:
            return False
        if self.state == "focus":
            if self._focused_accumulated < self.focus_sec:
                return False
            self.state = "rest"
        else:
            if now - self._phase_started < self.rest_sec:
                return False
            self.state = "focus"
            self._focused_accumulated = 0.0
            self._sit_event_sent = False
            self._last_focus_hit = False
        self._phase_started = now
        for rule in self._rules.values():
            rule.reset()
        self._phone_rule.reset()
        return True

    def _update_focus_time(self, observation: Observation) -> None:
        now = observation.timestamp
        focused = (
            observation.person_present
            and not (
                observation.phone_strong
                or observation.phone_weak
                or observation.phone_body_overlap
                or (observation.phone_near_hand and observation.head_down)
            )
            and not observation.lying_pose
        )

        if not observation.person_present:
            if self._away_since is None:
                self._away_since = now
            elif now - self._away_since >= self.away_reset_sec:
                self._focused_accumulated = 0.0
                self._sit_event_sent = False
        else:
            self._away_since = None

        if (
            self.state == "focus"
            and focused
            and self._last_focus_hit
            and self._last_observation_at is not None
        ):
            elapsed = now - self._last_observation_at
            # 推理暂停或摄像头断线期间不能算作专注时间。
            if 0 <= elapsed <= 5:
                self._focused_accumulated += elapsed

        self._last_observation_at = now
        self._last_focus_hit = focused

    def update(self, observation: Observation) -> EngineOutput:
        now = observation.timestamp
        self._update_focus_time(observation)
        previous_state = self.state
        state_changed = self._advance_phase(now)
        assert self._phase_started is not None
        events: list[EventMessage] = []
        alerts_paused = now < self._muted_until or (
            self.state == "rest" and self.pause_during_rest
        )

        # 番茄钟进入休息阶段本身就是“久坐”提醒，不能被休息期抑制吞掉。
        if (
            state_changed
            and previous_state == "focus"
            and self.state == "rest"
            and "sit_too_long" in self.enabled
            and now >= self._muted_until
        ):
            events.append(
                EventMessage(
                    behavior="sit_too_long",
                    confidence=1.0,
                    duration_sec=round(self._focused_accumulated, 1),
                    event="wellness_reminder",
                )
            )
            self._sit_event_sent = True

        phone_strong = observation.phone_strong or (
            observation.phone_near_hand and observation.head_down
        )
        phone_overlap = observation.person_present and observation.phone_body_overlap
        phone_strong = observation.person_present and phone_strong
        phone_weak = observation.person_present and observation.phone_weak
        phone_overlap_confidence = _confidence_or_fallback(
            observation.phone_overlap_confidence,
            observation.confidence,
        )
        phone_strong_confidence = _confidence_or_fallback(
            observation.phone_strong_confidence,
            observation.confidence,
        )
        phone_weak_confidence = _confidence_or_fallback(
            observation.phone_weak_confidence,
            observation.confidence,
        )
        lying_confidence = _confidence_or_fallback(
            observation.lying_confidence,
            observation.confidence,
        )
        conditions = {
            "lying": observation.person_present and observation.lying_pose,
            "away": not observation.person_present,
        }
        if alerts_paused:
            # 静音/休息结束后重新累计完整时长，避免一恢复就立刻提醒。
            for rule in self._rules.values():
                rule.reset()
            self._phone_rule.reset()
        else:
            phone_event = self._phone_rule.update(
                now,
                phone_overlap,
                phone_strong,
                phone_weak,
                phone_overlap_confidence,
                phone_strong_confidence,
                phone_weak_confidence,
            )
            if phone_event and "phone" in self.enabled:
                events.append(phone_event)
            for name, rule in self._rules.items():
                confidence = (
                    lying_confidence if name == "lying" else observation.confidence
                )
                event = rule.update(now, conditions[name], confidence)
                if event and name in self.enabled:
                    events.append(event)

        focus_elapsed = self._focused_accumulated if self.state == "focus" else 0.0
        if (
            "sit_too_long" in self.enabled
            and self.state == "focus"
            and focus_elapsed >= self.sit_too_long_sec
            and not self._sit_event_sent
            and not alerts_paused
        ):
            self._sit_event_sent = True
            events.append(
                EventMessage(
                    behavior="sit_too_long",
                    confidence=1.0,
                    duration_sec=round(focus_elapsed, 1),
                    event="wellness_reminder",
                )
            )

        return EngineOutput(
            events=tuple(events),
            state_changed=state_changed,
            state=self.state,
            state_since_sec=now - self._phase_started,
        )
