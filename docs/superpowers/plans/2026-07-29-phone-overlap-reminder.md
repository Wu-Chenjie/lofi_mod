# Phone/Body Overlap Reminder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` (recommended) or `executing-plans` to implement this plan task-by-task. Use `test-driven-development` for every behavior change and `verification-before-completion` before any completion claim.

**Goal:** 当同一路摄像头中的手机检测框与主人体框明显重叠约 2 秒时，可靠地产生一次 `phone` 事件，并沿用现有聪音原生点击反馈；现有 10 秒强证据和 18 秒弱证据继续作为备用通道。

**Architecture:** 在单路 `VisionInference` 内新增纯几何 `phone_body_overlap` 证据，使其只依赖 Detect 的主人体框和手机框；`PhoneTemporalRule` 扩展为重叠、强、弱三个时间窗口，但共享锁存和冷却。多摄像头层只合并已经在单路内成立的布尔证据。协议与 Mod 原生反应路径不变。

**Tech Stack:** Python 3.12、Pydantic 2、NumPy、OpenCV、Ultralytics、`unittest`；C# net8 xUnit 仅用于回归验证现有 Mod 路由。

**Design source:** `docs/superpowers/specs/2026-07-29-phone-overlap-and-game-camera-design.md`

---

## File map

- Modify `detector/congyin_detector/config.py`: add the four overlap defaults and validation.
- Modify `detector/config.yaml`: publish the confirmed production thresholds.
- Modify `detector/congyin_detector/inference.py`: compute phone/person overlap without Pose keypoints and expose diagnostics.
- Modify `detector/congyin_detector/behavior.py`: add the fast overlap window to the shared phone state machine.
- Modify `detector/main.py`: wire configuration and show overlap/window progress in the desktop diagnostic view.
- Modify `detector/tests/test_config.py`: cover defaults and invalid overlap thresholds.
- Modify `detector/tests/test_inference.py`: cover geometry, multiple phones, invalid boxes, and Detect-only fallback.
- Modify `detector/tests/test_behavior.py`: cover the three-channel latch, reset, cooldown, and progress.
- Modify `README.md`: document the new rule and diagnostics.
- Verify only `CongyinReminderMod/ReminderRoute.cs`, `CongyinReminderMod/NativeClickReactionBridge.cs`, `CongyinReminderMod/NativeReactionInvoker.cs`, and `CongyinReminderMod.Tests/*`: the Mod route is already implemented and must not be changed for this feature.

### Task 1: Add overlap configuration with backward-compatible defaults

**Files:**

- Modify: `detector/tests/test_config.py:8-47`
- Modify: `detector/congyin_detector/config.py:67-91`
- Modify: `detector/config.yaml:22-35`

- [ ] **Step 1: Write failing configuration tests**

Add these methods to `ConfigTests`:

```python
def test_phone_overlap_defaults_match_confirmed_design(self) -> None:
    behavior = AppConfig().behavior

    self.assertEqual(2.0, behavior.phone_overlap_sec)
    self.assertEqual(0.80, behavior.phone_overlap_vote_ratio)
    self.assertEqual(0.35, behavior.phone_overlap_area_ratio)
    self.assertEqual(0.80, behavior.phone_overlap_upper_body_ratio)

def test_old_config_without_overlap_fields_uses_defaults(self) -> None:
    config = AppConfig.model_validate(
        {"behavior": {"phone_sec": 12, "phone_weak_sec": 20}}
    )

    self.assertEqual(12, config.behavior.phone_sec)
    self.assertEqual(20, config.behavior.phone_weak_sec)
    self.assertEqual(2.0, config.behavior.phone_overlap_sec)
    self.assertEqual(0.35, config.behavior.phone_overlap_area_ratio)

def test_phone_overlap_ratios_must_be_in_zero_to_one_range(self) -> None:
    with self.assertRaises(ValueError):
        AppConfig.model_validate(
            {"behavior": {"phone_overlap_area_ratio": 1.01}}
        )
    with self.assertRaises(ValueError):
        AppConfig.model_validate(
            {"behavior": {"phone_overlap_upper_body_ratio": 0}}
        )
```

- [ ] **Step 2: Run the focused test and observe the expected failure**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_config -v
```

Expected: the new tests fail because `BehaviorConfig` has no overlap fields.

- [ ] **Step 3: Add the schema fields**

Insert these fields immediately after the existing strong/weak phone window fields in `BehaviorConfig`:

```python
phone_overlap_sec: float = Field(2, gt=0)
phone_overlap_vote_ratio: float = Field(0.80, gt=0, le=1)
phone_overlap_area_ratio: float = Field(0.35, gt=0, le=1)
phone_overlap_upper_body_ratio: float = Field(0.80, gt=0, le=1)
```

Do not change `phone_sec`, `phone_weak_sec`, their vote ratios, or the legacy `vote_ratio` migration validator.

- [ ] **Step 4: Publish the same values in the formal YAML**

Add below `phone_weak_vote_ratio`:

```yaml
  phone_overlap_sec: 2
  phone_overlap_vote_ratio: 0.80
  phone_overlap_area_ratio: 0.35
  phone_overlap_upper_body_ratio: 0.80
```

- [ ] **Step 5: Run focused tests and commit**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_config -v
git add detector/congyin_detector/config.py detector/tests/test_config.py detector/config.yaml
git commit -m "feat: configure phone body overlap detection"
```

Expected: all configuration tests pass; old YAML without the new keys still loads.

### Task 2: Add pure phone/body geometry and Detect-only evidence

**Files:**

- Modify: `detector/tests/test_inference.py:1-79`
- Modify: `detector/congyin_detector/inference.py:20-154`

- [ ] **Step 1: Write failing pure-geometry tests**

Extend the import and add these tests:

```python
from congyin_detector.inference import (
    Box,
    VisionInference,
    phone_body_overlap,
)

def test_phone_overlap_hits_at_or_above_area_threshold(self) -> None:
    evidence = phone_body_overlap(
        [Box(65, 200, 165, 300, 0.82)],
        person_box(),
        area_ratio_threshold=0.35,
        upper_body_ratio=0.80,
    )

    self.assertTrue(evidence.hit)
    self.assertAlmostEqual(0.65, evidence.ratio)
    self.assertEqual(0.82, evidence.confidence)

def test_phone_overlap_below_area_threshold_is_negative(self) -> None:
    evidence = phone_body_overlap(
        [Box(-300, -100, 600, 600, 0.91)],
        person_box(),
        area_ratio_threshold=0.35,
        upper_body_ratio=0.80,
    )

    self.assertFalse(evidence.hit)
    self.assertAlmostEqual(200000 / 630000, evidence.ratio)
    self.assertEqual(0.0, evidence.confidence)

def test_phone_center_in_bottom_twenty_percent_is_negative(self) -> None:
    evidence = phone_body_overlap(
        [Box(220, 600, 320, 680, 0.88)],
        person_box(),
        area_ratio_threshold=0.35,
        upper_body_ratio=0.80,
    )

    self.assertFalse(evidence.hit)
    self.assertEqual(1.0, evidence.ratio)

def test_highest_valid_overlap_selects_its_phone_confidence(self) -> None:
    evidence = phone_body_overlap(
        [
            Box(65, 200, 165, 300, 0.61),
            Box(120, 250, 220, 350, 0.93),
        ],
        person_box(),
        area_ratio_threshold=0.35,
        upper_body_ratio=0.80,
    )

    self.assertTrue(evidence.hit)
    self.assertEqual(1.0, evidence.ratio)
    self.assertEqual(0.93, evidence.confidence)

def test_zero_area_phone_is_ignored(self) -> None:
    evidence = phone_body_overlap(
        [Box(200, 200, 200, 300, 0.99)],
        person_box(),
        area_ratio_threshold=0.35,
        upper_body_ratio=0.80,
    )

    self.assertFalse(evidence.hit)
    self.assertEqual(0.0, evidence.ratio)
```

The second case deliberately has its center inside the subject while only `200000 / 630000` of the phone box intersects the person, isolating the 0.35 area rule.

- [ ] **Step 2: Add a failing Detect-only integration test**

Add `SimpleNamespace` and `torch` imports, then add a small box factory and test:

```python
from types import SimpleNamespace

import torch

def raw_box(class_id: int, box: tuple[float, float, float, float], confidence: float):
    return SimpleNamespace(
        cls=torch.tensor(float(class_id)),
        xyxy=torch.tensor([box], dtype=torch.float32),
        conf=torch.tensor(confidence),
    )

def test_detect_only_result_keeps_phone_overlap_fast_path(self) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    detect = SimpleNamespace(
        boxes=[
            raw_box(0, (100, 100, 500, 700), 0.90),
            raw_box(67, (220, 250, 320, 350), 0.82),
        ]
    )
    pose = SimpleNamespace(boxes=None, keypoints=None)

    result = self.vision._build_result(frame, 10.0, detect, pose)

    self.assertTrue(result.observation.phone_body_overlap)
    self.assertEqual(1.0, result.phone_overlap_ratio)
    self.assertFalse(result.observation.phone_strong)
    self.assertFalse(result.observation.phone_weak)
    self.assertAlmostEqual(0.82, result.observation.confidence)
```

- [ ] **Step 3: Run and verify failures**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_inference -v
```

Expected: import failure for `phone_body_overlap`, then missing `phone_body_overlap`/`phone_overlap_ratio` fields.

- [ ] **Step 4: Implement the pure geometry helper**

Add below `Box`:

```python
@dataclass(frozen=True, slots=True)
class PhoneOverlapEvidence:
    hit: bool
    ratio: float
    confidence: float


def phone_body_overlap(
    phones: list[Box],
    person: Box,
    area_ratio_threshold: float,
    upper_body_ratio: float,
) -> PhoneOverlapEvidence:
    max_ratio = 0.0
    best_valid_ratio = -1.0
    best_confidence = 0.0
    person_height = max(0.0, person.y2 - person.y1)
    upper_body_bottom = person.y1 + person_height * upper_body_ratio

    for phone in phones:
        phone_width = max(0.0, phone.x2 - phone.x1)
        phone_height = max(0.0, phone.y2 - phone.y1)
        phone_area = phone_width * phone_height
        if phone_area <= 0:
            continue

        intersection_width = max(
            0.0, min(person.x2, phone.x2) - max(person.x1, phone.x1)
        )
        intersection_height = max(
            0.0, min(person.y2, phone.y2) - max(person.y1, phone.y1)
        )
        ratio = intersection_width * intersection_height / phone_area
        max_ratio = max(max_ratio, ratio)
        center_x, center_y = phone.center
        valid_position = (
            person.x1 <= center_x <= person.x2
            and center_y <= upper_body_bottom
        )
        if (
            valid_position
            and ratio >= area_ratio_threshold
            and ratio > best_valid_ratio
        ):
            best_valid_ratio = ratio
            best_confidence = phone.confidence

    return PhoneOverlapEvidence(
        hit=best_valid_ratio >= 0,
        ratio=max_ratio,
        confidence=best_confidence,
    )
```

`ratio` intentionally reports the largest valid-area phone/person intersection even when the position or threshold fails, so the desktop diagnostic can distinguish “phone detected” from “geometry accepted.” Only `confidence` comes from the highest-ratio phone that passes all three rules.

- [ ] **Step 5: Expose overlap in inference results and observations**

Add to `InferenceResult`:

```python
phone_overlap_ratio: float
```

Add to `Observation` in `behavior.py` now so `_build_result` can compile; Task 3 will wire its time window:

```python
phone_body_overlap: bool = False
```

In `_build_result`, initialize and calculate overlap before the Pose-dependent block:

```python
phone_overlap = PhoneOverlapEvidence(False, 0.0, 0.0)
confidence = person_box.confidence if person_box else 0.0
if person_box is not None:
    phone_overlap = phone_body_overlap(
        phone_boxes,
        person_box,
        self.behavior.phone_overlap_area_ratio,
        self.behavior.phone_overlap_upper_body_ratio,
    )
    if phone_overlap.hit:
        confidence = min(confidence, phone_overlap.confidence)

if person_box is not None and keypoints is not None:
    phone_strong, phone_weak, phone_near_hand, phone_conf = self._classify_phone(
        phone_boxes, person_box, keypoints
    )
    head_down = self._head_down(keypoints)
    lying_pose = self._lying(keypoints)
    if phone_strong or phone_weak:
        confidence = min(confidence, phone_conf)
```

Pass these fields when constructing the two result objects:

```python
observation = Observation(
    timestamp=timestamp,
    person_present=person_box is not None,
    phone_near_hand=phone_near_hand,
    head_down=head_down,
    phone_body_overlap=phone_overlap.hit,
    phone_strong=phone_strong,
    phone_weak=phone_weak,
    lying_pose=lying_pose,
    confidence=max(0.0, min(1.0, confidence)),
)

return InferenceResult(
    observation=observation,
    frame=frame,
    person_box=person_box,
    phone_boxes=phone_boxes,
    keypoints=keypoints,
    phone_overlap_ratio=phone_overlap.ratio,
)
```

- [ ] **Step 6: Run focused inference tests and commit**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_inference -v
git add detector/congyin_detector/inference.py detector/congyin_detector/behavior.py detector/tests/test_inference.py
git commit -m "feat: detect phone overlap with the primary subject"
```

Expected: geometry and Detect-only cases pass; all existing wrist/head inference cases remain unchanged.

### Task 3: Extend the phone state machine to three shared channels

**Files:**

- Modify: `detector/tests/test_behavior.py:6-154`
- Modify: `detector/congyin_detector/behavior.py:10-265`

- [ ] **Step 1: Extend the test engine helper and write failing overlap-window tests**

Add these defaults to `make_engine` before `phone_sec`:

```python
phone_overlap_sec=2,
phone_overlap_vote_ratio=0.8,
```

Add these tests:

```python
def test_overlap_phone_evidence_triggers_at_two_seconds_and_eighty_percent(self) -> None:
    engine = self.make_engine(cooldown_sec=60)
    hits = [True, True, False, True, True]
    outputs = [
        engine.update(obs(index * 0.5, phone_body_overlap=hit))
        for index, hit in enumerate(hits)
    ]

    events = [event for output in outputs for event in output.events]
    self.assertEqual(["phone"], [event.behavior for event in events])
    self.assertEqual(2.0, events[0].duration_sec)

def test_overlap_window_emits_only_once_while_behavior_continues(self) -> None:
    engine = self.make_engine(cooldown_sec=0)
    outputs = [
        engine.update(obs(index * 0.5, phone_body_overlap=True))
        for index in range(15)
    ]

    self.assertEqual(1, sum(len(output.events) for output in outputs))

def test_three_explicit_phone_negatives_clear_all_windows_but_not_cooldown(self) -> None:
    engine = self.make_engine(
        phone_sec=2,
        phone_weak_sec=3,
        cooldown_sec=60,
    )
    first = [
        engine.update(obs(index * 0.5, phone_body_overlap=True))
        for index in range(5)
    ]
    for timestamp in (2.5, 3.0, 3.5):
        engine.update(obs(timestamp))
    cleared = engine.phone_progress
    second = [
        engine.update(obs(timestamp, phone_strong=True))
        for timestamp in (4.0, 4.5, 5.0, 5.5, 6.0)
    ]

    self.assertEqual(1, sum(len(output.events) for output in first + second))
    self.assertFalse(cleared.latched)
    self.assertEqual(0.0, cleared.overlap.elapsed_sec)

def test_three_negatives_allow_a_new_overlap_after_cooldown(self) -> None:
    engine = self.make_engine(cooldown_sec=1)
    outputs = [
        engine.update(obs(index * 0.5, phone_body_overlap=True))
        for index in range(5)
    ]
    for timestamp in (2.5, 3.0, 3.5):
        outputs.append(engine.update(obs(timestamp)))
    outputs.extend(
        engine.update(obs(timestamp, phone_body_overlap=True))
        for timestamp in (4.0, 4.5, 5.0, 5.5, 6.0)
    )

    self.assertEqual(2, sum(len(output.events) for output in outputs))

def test_overlap_progress_reports_time_votes_and_reset(self) -> None:
    engine = self.make_engine()
    engine.update(obs(0.0, phone_body_overlap=True))
    engine.update(obs(0.5, phone_body_overlap=False))
    engine.update(obs(1.0, phone_body_overlap=True))

    overlap = engine.phone_progress.overlap
    self.assertEqual(1.0, overlap.elapsed_sec)
    self.assertEqual(2.0, overlap.duration_sec)
    self.assertAlmostEqual(2 / 3, overlap.vote_ratio)
    self.assertEqual(0.8, overlap.required_vote_ratio)

    engine.mark_unavailable()
    self.assertEqual(0.0, engine.phone_progress.overlap.elapsed_sec)

def test_merged_views_only_or_preclassified_overlap_evidence(self) -> None:
    merged = merge_observations(
        [obs(1, phone_body_overlap=False), obs(1, phone_body_overlap=False)],
        1,
    )

    self.assertFalse(merged.phone_body_overlap)
```

- [ ] **Step 2: Run and verify the new constructor/progress tests fail**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_behavior -v
```

Expected: failures for missing overlap constructor parameters and `PhoneRuleProgress.overlap`.

- [ ] **Step 3: Extend merge semantics and progress types**

In `merge_observations`, derive overlap only from each fully classified single-camera observation:

```python
phone_body_overlap = any(item.phone_body_overlap for item in observations)
```

Include it in the relevant-confidence filter and returned `Observation`:

```python
if observation.person_present
or observation.phone_body_overlap
or strong_for(observation)
or observation.phone_weak
or observation.lying_pose
```

```python
phone_body_overlap=phone_body_overlap,
```

Extend the progress record:

```python
@dataclass(frozen=True, slots=True)
class PhoneRuleProgress:
    overlap: PhoneWindowProgress
    strong: PhoneWindowProgress
    weak: PhoneWindowProgress
    latched: bool
```

- [ ] **Step 4: Replace `PhoneTemporalRule` with a three-window shared-latch implementation**

Use this public state and update ordering:

```python
class PhoneTemporalRule:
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
        confidence: float,
    ) -> EventMessage | None:
        latest = self._weak_samples or self._strong_samples or self._overlap_samples
        if latest:
            gap = now - latest[-1][0]
            if gap < 0 or gap > self.MAX_SAMPLE_GAP_SEC:
                self.reset()

        combined_weak = strong or weak
        any_phone_evidence = overlap or combined_weak
        if any_phone_evidence:
            self._negative_streak = 0
        else:
            self._negative_streak += 1

        self._overlap_samples.append((now, overlap, confidence))
        self._strong_samples.append((now, strong, confidence))
        self._weak_samples.append((now, combined_weak, confidence))
        self._prune(self._overlap_samples, now - self.overlap_duration_sec)
        self._prune(self._strong_samples, now - self.strong_duration_sec)
        self._prune(self._weak_samples, now - self.weak_duration_sec)

        if self._negative_streak >= 3:
            self._overlap_samples.clear()
            self._strong_samples.clear()
            self._weak_samples.clear()
            self._negative_streak = 0
            self._latched = False
            return None

        if self._latched or now - self._last_emitted < self.cooldown_sec:
            return None

        candidates = (
            (
                self._overlap_samples,
                self.overlap_duration_sec,
                self.overlap_vote_ratio,
                overlap,
            ),
            (
                self._strong_samples,
                self.strong_duration_sec,
                self.strong_vote_ratio,
                strong,
            ),
            (
                self._weak_samples,
                self.weak_duration_sec,
                self.weak_vote_ratio,
                combined_weak,
            ),
        )
        for samples, duration, vote_ratio, current_hit in candidates:
            matched = self._window_hits(
                samples, duration, vote_ratio, current_hit
            )
            if matched is None:
                continue
            self._latched = True
            self._last_emitted = now
            mean_confidence = sum(sample[2] for sample in matched) / len(matched)
            first_hit_at = next(sample[0] for sample in matched if sample[1])
            return EventMessage(
                behavior="phone",
                confidence=round(mean_confidence, 3),
                duration_sec=round(max(now - first_hit_at, duration), 1),
            )
        return None
```

Keep the existing `_prune`, `_window_hits`, and `_progress_for` helpers unchanged. Candidate order is overlap, strong, weak so a frame satisfying multiple ready windows reports the confirmed 2-second route. `reset()` intentionally preserves `_last_emitted`, so a camera reset cannot bypass the 60-second cooldown.

- [ ] **Step 5: Wire the new parameters through `BehaviorEngine`**

Add before the existing `phone_sec` arguments:

```python
phone_overlap_sec: float,
phone_overlap_vote_ratio: float,
```

Construct the phone rule with:

```python
self._phone_rule = PhoneTemporalRule(
    phone_overlap_sec,
    phone_overlap_vote_ratio,
    phone_sec,
    phone_strong_vote_ratio,
    phone_weak_sec,
    phone_weak_vote_ratio,
    cooldown_sec,
)
```

Treat overlap as non-focus time:

```python
observation.phone_body_overlap
or observation.phone_strong
or observation.phone_weak
or (observation.phone_near_hand and observation.head_down)
```

Derive the person-gated values and update all three channels:

```python
phone_overlap = observation.person_present and observation.phone_body_overlap
phone_strong = observation.phone_strong or (
    observation.phone_near_hand and observation.head_down
)
phone_strong = observation.person_present and phone_strong
phone_weak = observation.person_present and observation.phone_weak

phone_event = self._phone_rule.update(
    now,
    phone_overlap,
    phone_strong,
    phone_weak,
    observation.confidence,
)
```

Extend `apply_thresholds` so `phone_overlap_sec`, `phone_sec`, and `phone_weak_sec` update only their corresponding duration, then clear accumulated samples. Because `reset()` does not change `_last_emitted`, a live threshold change cannot bypass the shared cooldown:

```python
duration_attributes = {
    "phone_overlap_sec": "overlap_duration_sec",
    "phone_sec": "strong_duration_sec",
    "phone_weak_sec": "weak_duration_sec",
}
if key in duration_attributes and value > 0:
    setattr(self._phone_rule, duration_attributes[key], float(value))
    self._phone_rule.reset()
    applied[key] = float(value)
    continue
```

- [ ] **Step 6: Run behavior and full detector tests**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_behavior -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
```

Expected: the overlap path emits once at 2 seconds/80%, three negatives clear all progress, cooldown is retained, and the existing strong/weak/lying/away/sitting tests pass.

- [ ] **Step 7: Commit the three-channel state machine**

```powershell
git add detector/congyin_detector/behavior.py detector/tests/test_behavior.py
git commit -m "feat: add fast phone overlap time window"
```

### Task 4: Wire runtime configuration and diagnostics

**Files:**

- Modify: `detector/main.py:43-87`
- Modify: `detector/congyin_detector/inference.py:268-336`
- Modify: `README.md:71-89`

- [ ] **Step 1: Pass overlap configuration into the engine**

Add before the existing `phone_sec` arguments in `build_engine`:

```python
phone_overlap_sec=behavior.phone_overlap_sec,
phone_overlap_vote_ratio=behavior.phone_overlap_vote_ratio,
```

- [ ] **Step 2: Add overlap evidence to each diagnostic frame**

Change the first two debug lines to:

```python
first_line = (
    f"{state.upper()} person={int(flags.person_present)} "
    f"phone={int(bool(result.phone_boxes))} wrist={int(wrists_visible)} "
    f"head_down={int(flags.head_down)}"
)
second_line = (
    f"phone_overlap={int(flags.phone_body_overlap)} "
    f"ratio={result.phone_overlap_ratio:.0%} "
    f"strong={int(flags.phone_strong)} weak={int(flags.phone_weak)} "
    f"lying={int(flags.lying_pose)}"
)
```

Do not change detection or drawing based on `ui.draw_keypoints`; that setting is outside this feature.

- [ ] **Step 3: Add overlap window progress before S/W progress**

In `draw_preview_mosaic`, prepend:

```python
overlap = phone_progress.overlap
metrics += (
    f" O={overlap.elapsed_sec:.1f}/{overlap.duration_sec:.1f}s"
    f" {overlap.vote_ratio:.0%}/{overlap.required_vote_ratio:.0%}"
    f" S={strong.elapsed_sec:.1f}/{strong.duration_sec:.1f}s"
    f" {strong.vote_ratio:.0%}/{strong.required_vote_ratio:.0%}"
    f" W={weak.elapsed_sec:.1f}/{weak.duration_sec:.1f}s"
    f" {weak.vote_ratio:.0%}/{weak.required_vote_ratio:.0%}"
)
```

Retain `LATCH`, camera age, and model FPS. If the 640px panel truncates the line, reduce only the metrics font scale from `0.48` to `0.40`; do not remove fields.

- [ ] **Step 4: Update operating documentation**

In the parameter table add the four overlap keys. Replace the strong/weak-only paragraph with a three-channel description:

```text
手机主体重叠快通道使用 2 秒/80% 窗口：手机框至少 35% 位于主人体框内，且手机中心位于人体顶部 80% 区域。该规则不依赖姿态关键点。原有手腕+低头的 10 秒强通道和关键点不可靠时的 18 秒弱通道继续作为备用；三条通道共享一次锁存和 60 秒冷却。
```

Document the preview fields `phone_overlap` and `ratio` alongside O/S/W progress.

- [ ] **Step 5: Run static and automated checks, then commit**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
git diff --check
git add detector/main.py detector/congyin_detector/inference.py README.md
git commit -m "docs: expose phone overlap diagnostics"
```

Expected: all detector tests pass and `git diff --check` prints nothing.

### Task 5: Verify and harden the native-click route, then perform focused acceptance

> Quality-review correction: the installed game exposes `ReactionType.Click`. The Mod must resolve `Click` by member name and keep the full fallback policy independently testable.

**Files:**

- Verify only: `CongyinReminderMod/ReminderRoute.cs`
- Modify: `CongyinReminderMod/NativeClickReactionBridge.cs`
- Modify: `CongyinReminderMod/NativeReactionInvoker.cs`
- Create: `CongyinReminderMod/ReminderDispatcher.cs`
- Modify: `CongyinReminderMod/ReminderPlayer.cs`
- Verify only: `CongyinReminderMod.Tests/ReminderRouteTests.cs`
- Modify: `CongyinReminderMod.Tests/NativeReactionInvokerTests.cs`
- Create: `CongyinReminderMod.Tests/ReminderDispatcherTests.cs`
- Read runtime logs: `detector/logs/detector.log`
- Read runtime logs: `D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story\BepInEx\LogOutput.log`

- [ ] **Step 1: Run complete Python and C# regression suites**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --check
```

Expected: every test passes. Route and dispatcher tests prove that `phone` selects native click, native success suppresses legacy feedback, native false/error follows animation → voice → audio, and `away`/`sit_too_long` never attempts native click.

- [ ] **Step 2: Confirm there is no unnecessary Mod code delta**

```powershell
git diff -- CongyinReminderMod CongyinReminderMod.Tests
```

Expected: Mod deltas are limited to the intentional `Click` contract correction, pure dispatcher extraction, tests and documentation. There is no detector protocol change: `phone` still flows through `NativeClickReactionBridge.TryReact()` to the exact `Bulbul.FacilityClickHeroine.ReactionReady(Click)` contract, with `Click` resolved by member name rather than assumed from numeric value `0`; fallback text/audio remains intact.

- [ ] **Step 3: Run the focused live reminder acceptance after the combined feature is deployed**

Use the formal configuration and perform five independent trials. Wait for the 60-second cooldown to expire between trials; do not lower production thresholds just to make the acceptance faster:

1. Hold the phone at chest or face level so its box visibly overlaps the primary person box.
2. Confirm `phone_overlap=1`, ratio at least 35%, and O progress reaches 2.0 seconds with at least 80% votes.
3. Confirm one `phone` event appears in `detector.log` and聪音 performs the same native feedback as a normal click.
4. Move the phone fully away for at least three 5 Hz inference frames before the next trial.
5. Confirm no second event occurs inside the 60-second cooldown even though the latch has cleared, then wait for cooldown expiry before starting the next counted trial.

Then leave the phone on the desk outside the person box for five minutes. Expected: zero `phone` events. During a story/animation state that rejects the native click, expected behavior is the existing text plus audio fallback without freezing the game.

- [ ] **Step 4: Record results without committing runtime artifacts**

Do not add `detector/logs`, temporary acceptance YAML, model weights, `.superpowers`, the built DLL, or game files to Git. If an acceptance criterion fails, retain the formal thresholds and report the exact failed layer: detection, geometry, temporal window, WebSocket event, native click, or fallback.

---

## Completion gate

This plan is complete only when:

- the pure geometry tests cover threshold, bottom exclusion, multiple phones, zero-area boxes, and no-Pose operation;
- the state machine tests cover 2 seconds/80%, one-shot latch, three-negative reset, shared 60-second cooldown, outage reset, and existing fallback paths;
- full Python and C# tests pass;
- five live chest/face trials expose geometry/progress diagnostics and produce the expected native/fallback behavior;
- no system keyboard hooks or Mod protocol changes have been introduced.
