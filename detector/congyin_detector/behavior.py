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
    lying_pose: bool = False
    confidence: float = 0.0


def merge_observations(observations: list[Observation], timestamp: float) -> Observation:
    """合并同一时刻的多摄像头观察；组合行为必须在同一路画面内成立。"""
    if not observations:
        return Observation(timestamp=timestamp, person_present=False)
    phone_hit = any(
        observation.phone_near_hand and observation.head_down
        for observation in observations
    )
    lying_hit = any(observation.lying_pose for observation in observations)
    relevant_confidences = [
        observation.confidence
        for observation in observations
        if observation.person_present
        or (observation.phone_near_hand and observation.head_down)
        or observation.lying_pose
    ]
    return Observation(
        timestamp=timestamp,
        person_present=any(observation.person_present for observation in observations),
        phone_near_hand=phone_hit,
        head_down=phone_hit,
        lying_pose=lying_hit,
        confidence=max(relevant_confidences, default=0.0),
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
        lying_sec: float,
        away_sec: float,
        sit_too_long_sec: float,
        vote_ratio: float,
        cooldown_sec: float,
        pomodoro_enabled: bool = True,
        focus_sec: float = 3000,
        rest_sec: float = 600,
        pause_during_rest: bool = True,
    ) -> None:
        self.enabled = set(enabled)
        self._rules = {
            name: TemporalRule(BehaviorRule(name, duration, vote_ratio, cooldown_sec))
            for name, duration in {
                "phone": phone_sec,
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
        self._last_observation_at = None
        self._last_focus_hit = False
        self._away_since = None

    def apply_thresholds(self, thresholds: dict[str, float]) -> dict[str, float]:
        applied: dict[str, float] = {}
        for key, value in thresholds.items():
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
        allowed = set(self._rules) | {"sit_too_long"}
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
        return True

    def _update_focus_time(self, observation: Observation) -> None:
        now = observation.timestamp
        focused = (
            observation.person_present
            and not (observation.phone_near_hand and observation.head_down)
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

        conditions = {
            "phone": observation.person_present
            and observation.phone_near_hand
            and observation.head_down,
            "lying": observation.person_present and observation.lying_pose,
            "away": not observation.person_present,
        }
        if alerts_paused:
            # 静音/休息结束后重新累计完整时长，避免一恢复就立刻提醒。
            for rule in self._rules.values():
                rule.reset()
        else:
            for name, rule in self._rules.items():
                event = rule.update(now, conditions[name], observation.confidence)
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
