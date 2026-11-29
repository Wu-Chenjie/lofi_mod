# Congyin Reminder Reliability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让双摄像头检测端可由托盘安全管理，提高胸口/脸前玩手机的召回率，并让 `phone`/`lying` 在可用时触发聪音原生点击反馈而不影响外接键盘。

**Architecture:** 检测端继续通过本机 WebSocket 与 BepInEx Mod 通信，但把摄像头、托盘、预览和推理调度拆成独立组件；两路画面一次批量执行 Detect、一次批量执行 Pose，并在单路画面内生成强/弱手机证据。Mod 用纯反射调用器验证 `FacilityClickHeroine.ReactionReady(Click)`，并按名称确认参数枚举存在 `Click` 成员；Unity 适配层负责查找场景实例，提醒路由在调用失败时回退到现有音频。

**Tech Stack:** Python 3.12、Pydantic 2、OpenCV、Ultralytics YOLO11/YOLOv8 Pose、PyTorch CUDA、pystray/Pillow、C# netstandard2.1、BepInEx 5、Unity Mono、PowerShell。

---

## File map

### Detector files

- Modify `detector/congyin_detector/config.py`: fixed-camera, split-model, dual-phone-window, preview and logging configuration, including legacy field migration.
- Modify `detector/congyin_detector/behavior.py`: per-camera strong/weak phone evidence and shared latch/cooldown state machine.
- Modify `detector/congyin_detector/inference.py`: YOLO11s Detect, lightweight Pose, CUDA FP16 selection, batch inference, subject association and debug evidence.
- Modify `detector/congyin_detector/capture.py`: make camera workers explicitly restartable without touching another device.
- Create `detector/congyin_detector/camera_manager.py`: own fixed camera workers, staggered startup, health snapshots and targeted restart.
- Create `detector/congyin_detector/scheduler.py`: monotonic 5 Hz inference scheduling independent of source camera FPS.
- Create `detector/congyin_detector/tray.py`: thread-safe tray command queue and Windows tray UI.
- Create `detector/congyin_detector/preview.py`: OpenCV preview lifecycle whose title-bar X hides rather than recreates the window.
- Modify `detector/main.py`: compose manager, scheduler, batch inference, tray commands, preview and failure isolation.
- Modify `detector/config.yaml`: formal two-camera balanced defaults.
- Modify `detector/requirements.txt` and `detector/pyproject.toml`: tray dependencies.
- Modify and create tests under `detector/tests/`: unit coverage for configuration migration, phone rules, inference batching, camera isolation, tray routing, preview close and scheduler timing.

### Mod files

- Create `CongyinReminderMod/ReminderRoute.cs`: pure routing rule that limits native feedback to `phone` and `lying`.
- Create `CongyinReminderMod/NativeReactionInvoker.cs`: pure reflection validation and invocation of a one-enum-argument bool method.
- Create `CongyinReminderMod/NativeClickReactionBridge.cs`: resolve the game type and live Unity instance, invoke the named Click reaction, and rate-limit failures.
- Modify `CongyinReminderMod/ReminderPlayer.cs`: show text first, use native reaction when eligible, and retain audio fallback.
- Modify `CongyinReminderMod/ModSettings.cs`: add a debug-hotkey master switch defaulting to false.
- Modify `CongyinReminderMod/Plugin.cs`: avoid polling F8/F9 unless debug hotkeys are enabled.
- Create `CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj` and test files: test pure routing and reflection without loading Unity.

### Deployment and documentation files

- Modify `scripts/build_and_deploy_mod.ps1` and `deploy.sh`: back up the installed DLL and generated Mod configuration before overwriting.
- Modify `README.md`: document tray behavior, fixed dual cameras, new models/rules, disabled hotkeys, rollback and acceptance procedure.

---

### Task 1: Add configuration defaults and legacy migration

**Files:**
- Modify: `detector/congyin_detector/config.py:14-106`
- Modify: `detector/tests/test_config.py`
- Modify: `detector/config.yaml`

- [ ] **Step 1: Write failing configuration tests**

Append these tests to `ConfigTests`:

```python
def test_balanced_defaults_use_fixed_dual_cameras_and_split_models(self) -> None:
    config = AppConfig()
    self.assertEqual([0, 1], config.camera.indexes)
    self.assertEqual("yolo11s.pt", config.model.detect)
    self.assertEqual(832, config.model.detect_image_size)
    self.assertEqual(640, config.model.pose_image_size)
    self.assertEqual(0.20, config.model.detect_confidence)
    self.assertEqual(0.35, config.model.pose_confidence)
    self.assertEqual(5.0, config.model.target_fps)
    self.assertFalse(config.ui.preview)

def test_legacy_model_fields_fill_unspecified_split_fields(self) -> None:
    config = AppConfig.model_validate(
        {"model": {"image_size": 704, "confidence": 0.31, "infer_every_n_frames": 6}}
    )
    self.assertEqual(704, config.model.detect_image_size)
    self.assertEqual(704, config.model.pose_image_size)
    self.assertEqual(0.31, config.model.detect_confidence)
    self.assertEqual(0.31, config.model.pose_confidence)
    self.assertEqual(5.0, config.model.target_fps)

def test_empty_legacy_camera_indexes_resolve_once_to_primary_index(self) -> None:
    config = AppConfig.model_validate({"camera": {"index": 3, "indexes": []}})
    self.assertEqual([3], config.camera.indexes)
```

Update the import to `from congyin_detector.config import AppConfig, load_config`.

- [ ] **Step 2: Run the tests and verify the new assertions fail**

Run:

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_config -v
```

Expected: failures for missing split model fields, old camera defaults and `ui.preview=True`.

- [ ] **Step 3: Implement the configuration schema**

Use `Field(default_factory=list)` or an explicit lambda for collection defaults. Add these fields and migration validators:

```python
class CameraConfig(StrictModel):
    index: int = Field(0, ge=0)
    indexes: list[int] = Field(default_factory=lambda: [0, 1])
    startup_stagger_sec: float = Field(1.5, ge=0, le=10)
    probe_limit: int = Field(10, ge=1, le=32)
    probe_interval_sec: float = Field(10, ge=2)
    width: int = Field(1280, ge=320)
    height: int = Field(720, ge=240)
    fps: int = Field(30, ge=1, le=120)
    reconnect_sec: float = Field(2, ge=0.1)
    undistort: bool = False
    calibration_file: str = ""

class ModelConfig(StrictModel):
    detect: str = "yolo11s.pt"
    pose: str = "yolov8n-pose.pt"
    device: str = "auto"
    detect_image_size: int = Field(832, ge=320, le=1920)
    pose_image_size: int = Field(640, ge=320, le=1920)
    detect_confidence: float = Field(0.20, ge=0, le=1)
    pose_confidence: float = Field(0.35, ge=0, le=1)
    target_fps: float = Field(5.0, ge=1, le=30)
    image_size: int | None = Field(None, ge=320, le=1920)
    confidence: float | None = Field(None, ge=0, le=1)
    infer_every_n_frames: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def migrate_legacy_fields(self) -> "ModelConfig":
        supplied = self.model_fields_set
        if self.image_size is not None:
            if "detect_image_size" not in supplied:
                self.detect_image_size = self.image_size
            if "pose_image_size" not in supplied:
                self.pose_image_size = self.image_size
        if self.confidence is not None:
            if "detect_confidence" not in supplied:
                self.detect_confidence = self.confidence
            if "pose_confidence" not in supplied:
                self.pose_confidence = self.confidence
        return self
```

Extend `BehaviorConfig` with `phone_weak_sec=18`, `phone_weak_vote_ratio=0.80`, and rename the primary vote to `phone_strong_vote_ratio=0.70` while retaining `phone_sec` and `vote_ratio` as legacy inputs. Add `UiConfig.preview=False`. In `AppConfig`, add an `after` validator that replaces an explicitly empty `camera.indexes` with `[camera.index]`; this is a single startup choice and does not re-enable runtime probing.

- [ ] **Step 4: Set the formal YAML defaults**

Replace the camera/model/phone portions with:

```yaml
camera:
  index: 0
  indexes: [0, 1]
  startup_stagger_sec: 1.5
  width: 1280
  height: 720
  fps: 30
  reconnect_sec: 2
  undistort: false
  calibration_file: ""

model:
  detect: yolo11s.pt
  pose: yolov8n-pose.pt
  device: auto
  detect_image_size: 832
  pose_image_size: 640
  detect_confidence: 0.20
  pose_confidence: 0.35
  target_fps: 5

behavior:
  enabled: [phone, lying, away, sit_too_long]
  phone_sec: 10
  phone_weak_sec: 18
  phone_strong_vote_ratio: 0.70
  phone_weak_vote_ratio: 0.80
```

Keep the existing lying, away, sitting, cooldown and geometry fields. Set `ui.preview: false`.

- [ ] **Step 5: Run configuration and full detector tests**

Run:

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_config -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
```

Expected: all configuration tests and all pre-existing detector tests pass. The new behavior fields are additive until Task 2 wires them into `BehaviorEngine`.

- [ ] **Step 6: Commit the configuration slice**

```powershell
git add detector/congyin_detector/config.py detector/tests/test_config.py detector/config.yaml
git commit -m "feat: add balanced detector configuration"
```

### Task 2: Implement dual-window phone evidence with one latch

**Files:**
- Modify: `detector/congyin_detector/behavior.py:10-245`
- Modify: `detector/tests/test_behavior.py`
- Modify: `detector/main.py:31-47`

- [ ] **Step 1: Write failing strong/weak evidence tests**

Change the test helper defaults so `BehaviorEngine` receives `phone_strong_vote_ratio=0.7`, `phone_weak_sec=5`, and `phone_weak_vote_ratio=0.8`. Add:

```python
def test_strong_phone_evidence_uses_fast_window(self) -> None:
    engine = self.make_engine(phone_sec=3, phone_weak_sec=6)
    outputs = [engine.update(obs(t, phone_strong=True)) for t in range(5)]
    self.assertEqual(["phone"], [e.behavior for o in outputs for e in o.events])

def test_weak_phone_evidence_waits_for_slow_window(self) -> None:
    engine = self.make_engine(phone_sec=3, phone_weak_sec=5)
    early = [engine.update(obs(t, phone_weak=True)) for t in range(5)]
    self.assertFalse(any(output.events for output in early))
    late = engine.update(obs(5, phone_weak=True))
    self.assertEqual(["phone"], [event.behavior for event in late.events])

def test_unassociated_desktop_phone_is_negative_evidence(self) -> None:
    engine = self.make_engine(phone_sec=2, phone_weak_sec=3)
    outputs = [engine.update(obs(t)) for t in range(8)]
    self.assertFalse(any(output.events for output in outputs))

def test_strong_and_weak_windows_share_latch_and_cooldown(self) -> None:
    engine = self.make_engine(phone_sec=2, phone_weak_sec=3, cooldown_sec=20)
    outputs = [engine.update(obs(t, phone_strong=True)) for t in range(3)]
    outputs.extend(engine.update(obs(t, phone_weak=True)) for t in range(3, 9))
    self.assertEqual(1, sum(len(output.events) for output in outputs))

def test_camera_merge_never_assembles_phone_evidence_across_views(self) -> None:
    merged = merge_observations(
        [obs(1, phone_near_hand=True), obs(1, head_down=True)], 1
    )
    self.assertFalse(merged.phone_strong)
    self.assertFalse(merged.phone_weak)
```

- [ ] **Step 2: Run the focused tests and verify failure**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_behavior -v
```

Expected: `Observation` rejects `phone_strong`/`phone_weak`, and the engine lacks the weak-window arguments.

- [ ] **Step 3: Add explicit evidence fields and single-view merging**

Extend `Observation`:

```python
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
```

In `merge_observations`, compute each evidence level only from already-classified observations:

```python
def strong_for(item: Observation) -> bool:
    return item.phone_strong or (item.phone_near_hand and item.head_down)

phone_strong = any(strong_for(item) for item in observations)
phone_weak = any(item.phone_weak for item in observations)
return Observation(
    timestamp=timestamp,
    person_present=any(item.person_present for item in observations),
    phone_near_hand=any(
        item.phone_near_hand and (strong_for(item) or item.phone_weak)
        for item in observations
    ),
    head_down=any(item.head_down and strong_for(item) for item in observations),
    phone_strong=phone_strong,
    phone_weak=phone_weak,
    lying_pose=any(item.lying_pose for item in observations),
    confidence=max((item.confidence for item in observations), default=0.0),
)
```

- [ ] **Step 4: Implement a shared-latch phone rule**

Create `PhoneTemporalRule` beside `TemporalRule`. It owns two sample deques but one `_latched` and `_last_emitted`. Strong samples feed the fast window; `strong or weak` feeds the slow window. A helper must require the configured duration, vote ratio and a positive current sample. Three consecutive explicit negatives release the latch; gaps over `MAX_SAMPLE_GAP_SEC` clear both windows.

Use this exact public surface:

```python
class PhoneTemporalRule:
    MAX_SAMPLE_GAP_SEC = 5.0

    def __init__(
        self,
        strong_duration_sec: float,
        strong_vote_ratio: float,
        weak_duration_sec: float,
        weak_vote_ratio: float,
        cooldown_sec: float,
    ) -> None:
        self.strong_duration_sec = strong_duration_sec
        self.strong_vote_ratio = strong_vote_ratio
        self.weak_duration_sec = weak_duration_sec
        self.weak_vote_ratio = weak_vote_ratio
        self.cooldown_sec = cooldown_sec
        self._strong_samples: deque[tuple[float, bool, float]] = deque()
        self._weak_samples: deque[tuple[float, bool, float]] = deque()
        self._latched = False
        self._last_emitted = float("-inf")

    def reset(self) -> None:
        self._strong_samples.clear()
        self._weak_samples.clear()
        self._latched = False

    def update(
        self, now: float, strong: bool, weak: bool, confidence: float
    ) -> EventMessage | None:
        if self._weak_samples:
            gap = now - self._weak_samples[-1][0]
            if gap < 0 or gap > self.MAX_SAMPLE_GAP_SEC:
                self.reset()

        combined = strong or weak
        self._strong_samples.append((now, strong, confidence))
        self._weak_samples.append((now, combined, confidence))
        self._prune(self._strong_samples, now - self.strong_duration_sec)
        self._prune(self._weak_samples, now - self.weak_duration_sec)

        recent = list(self._weak_samples)[-3:]
        if len(recent) == 3 and all(not sample[1] for sample in recent):
            self._latched = False

        if self._latched or now - self._last_emitted < self.cooldown_sec:
            return None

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
```

Keep the boundary sample during pruning, matching `TemporalRule`, so non-divisible sample intervals can still cover the requested duration. On success the code above emits the complete `EventMessage`, sets the shared latch, and preserves the existing confidence/duration rounding.

In `BehaviorEngine`, store the phone rule separately and leave `lying`/`away` in `_rules`. Reset it in `mark_unavailable`, phase changes and muted/rest periods. Treat either phone evidence level as non-focus time. `apply_thresholds` must accept `phone_sec` and `phone_weak_sec` by rebuilding the phone rule with the other values unchanged.

For direct callers using the V2 observation shape, calculate `strong = observation.phone_strong or (observation.phone_near_hand and observation.head_down)` before updating the phone rule. This keeps existing tests and WebSocket control behavior compatible without allowing cross-camera assembly, because `merge_observations` performs that fallback separately for each input observation.

- [ ] **Step 5: Wire the new config into `build_engine`**

Pass:

```python
phone_sec=behavior.phone_sec,
phone_strong_vote_ratio=behavior.phone_strong_vote_ratio,
phone_weak_sec=behavior.phone_weak_sec,
phone_weak_vote_ratio=behavior.phone_weak_vote_ratio,
```

Keep the existing parameters for lying, away, sitting, cooldown and Pomodoro.

- [ ] **Step 6: Run all behavior tests**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_behavior -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
```

Expected: strong evidence triggers once on the fast window, weak evidence triggers once only on the slow window, and all existing away/lying/sitting tests pass.

- [ ] **Step 7: Commit the behavior state machine**

```powershell
git add detector/congyin_detector/behavior.py detector/tests/test_behavior.py detector/main.py
git commit -m "feat: add dual-window phone evidence"
```

### Task 3: Add subject-associated evidence and batched Detect/Pose inference

**Files:**
- Modify: `detector/congyin_detector/inference.py:1-213`
- Create: `detector/tests/test_inference.py`

- [ ] **Step 1: Write failing geometry and batching tests**

Create `test_inference.py` with helpers that produce a `Box(100, 100, 500, 700, 0.9)` and a 17x3 keypoint array. Cover these cases:

```python
class VisionInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = VisionInference.__new__(VisionInference)
        self.vision.behavior = BehaviorConfig()

    def test_phone_at_wrist_with_head_down_is_strong(self) -> None:
        points = keypoints(nose=(300, 260), left_wrist=(270, 360))
        evidence = self.vision._classify_phone(
            [Box(250, 330, 310, 410, 0.82)], person_box(), points
        )
        self.assertEqual((True, True, True, 0.82), evidence)

    def test_upper_body_phone_with_unreliable_wrists_is_weak(self) -> None:
        points = keypoints(nose=(300, 230), wrists_visible=False)
        evidence = self.vision._classify_phone(
            [Box(270, 250, 330, 350, 0.71)], person_box(), points
        )
        self.assertEqual((False, True, False, 0.71), evidence)

    def test_phone_outside_subject_is_not_evidence(self) -> None:
        points = keypoints(nose=(300, 220), left_wrist=(260, 360))
        evidence = self.vision._classify_phone(
            [Box(700, 500, 760, 580, 0.95)], person_box(), points
        )
        self.assertEqual((False, False, False, 0.0), evidence)

    def test_two_frames_use_one_detect_and_one_pose_predict_call(self) -> None:
        self.vision.config = ModelConfig(device="cpu")
        self.vision.device = "cpu"
        self.vision.half = False
        self.vision.detect_model = Mock()
        self.vision.pose_model = Mock()
        self.vision.detect_model.predict.return_value = [Mock(), Mock()]
        self.vision.pose_model.predict.return_value = [Mock(), Mock()]
        self.vision._build_result = Mock(side_effect=[Mock(), Mock()])
        frames = {0: np.zeros((32, 32, 3)), 1: np.zeros((32, 32, 3))}
        results = self.vision.infer_batch(frames, 10.0)
        self.assertEqual([0, 1], list(results))
        self.vision.detect_model.predict.assert_called_once()
        self.vision.pose_model.predict.assert_called_once()
```

The keypoint helper must set nose, shoulders, wrists and hips explicitly and mark all absent points with confidence `0.0`, so the test distinguishes missing pose data from a coordinate at the image origin.

- [ ] **Step 2: Run and verify failure**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_inference -v
```

Expected: `_classify_phone`, `_build_result` and `infer_batch` do not exist.

- [ ] **Step 3: Select the compute device once**

Import `torch`. In `VisionInference.__init__`, resolve `device="auto"` to `0` when CUDA is available and to `"cpu"` otherwise. Set `self.half = self.device != "cpu"`; log the selected device and precision. CPU always passes `half=False`.

- [ ] **Step 4: Implement one Detect batch and one Pose batch**

Replace the single-frame entry point with:

```python
def infer_batch(
    self, frames: dict[int, np.ndarray], timestamp: float
) -> dict[int, InferenceResult]:
    ordered = sorted(frames.items())
    sources = [frame for _, frame in ordered]
    detect_results = self.detect_model.predict(
        source=sources,
        imgsz=self.config.detect_image_size,
        conf=self.config.detect_confidence,
        classes=[0, 67],
        device=self.device,
        half=self.half,
        verbose=False,
    )
    pose_results = self.pose_model.predict(
        source=sources,
        imgsz=self.config.pose_image_size,
        conf=self.config.pose_confidence,
        device=self.device,
        half=self.half,
        verbose=False,
    )
    return {
        camera_index: self._build_result(frame, timestamp, detect, pose)
        for (camera_index, frame), detect, pose in zip(
            ordered, detect_results, pose_results, strict=True
        )
    }
```

Keep `infer(frame, timestamp)` as a compatibility wrapper around `{0: frame}` until the main loop migration is committed.

- [ ] **Step 5: Implement subject association and evidence classification**

Move result parsing into `_build_result`. `_classify_phone` returns `(strong, weak, near_hand, phone_confidence)` and evaluates each phone independently:

- center must fall inside the person box expanded by 15%; otherwise ignore it;
- wrist distance within `person.diagonal * phone_wrist_distance_ratio` plus reliable low-head pose gives strong evidence;
- wrist-associated phone with unreliable head pose gives weak evidence;
- when wrists are unavailable, phone center inside the upper 60% of the person box and within 35% of the person diagonal from nose or either shoulder center gives weak evidence;
- a phone not associated with the selected largest subject gives neither evidence.

Populate `Observation.phone_strong` and `Observation.phone_weak`. Keep `phone_near_hand` and `head_down` for diagnostics. Set event confidence to the minimum of person and phone confidence when phone evidence exists.

- [ ] **Step 6: Expand the debug overlay**

Render these per-camera fields in two short lines: `person`, `phone`, `wrist`, `head_down`, `strong`, `weak`, `lying`. Accept optional `metrics: str` in `draw_debug` so main can append camera age, model FPS and window progress without coupling inference to runtime state.

- [ ] **Step 7: Run inference and full detector tests**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_inference -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
```

Expected: all geometry and batching tests pass; no model weights are downloaded because tests construct the class without calling `__init__`.

- [ ] **Step 8: Commit inference changes**

```powershell
git add detector/congyin_detector/inference.py detector/tests/test_inference.py
git commit -m "feat: batch dual-camera phone inference"
```

### Task 4: Add isolated fixed-camera lifecycle management

**Files:**
- Modify: `detector/congyin_detector/capture.py:73-119`
- Create: `detector/congyin_detector/camera_manager.py`
- Create: `detector/tests/test_camera_manager.py`

- [ ] **Step 1: Write failing manager tests with fake workers**

Create a `FakeWorker` that records `start`/`stop` calls and returns configurable snapshots. Test:

```python
class CameraManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_all_uses_fixed_indexes_and_staggers(self) -> None:
        sleeps: list[float] = []
        manager = CameraManager(
            CameraConfig(indexes=[0, 1], startup_stagger_sec=1.5),
            worker_factory=FakeWorker,
            sleep=lambda seconds: record_sleep(sleeps, seconds),
        )
        await manager.start_all()
        self.assertEqual([0, 1], list(manager.workers))
        self.assertEqual([1.5], sleeps)

    async def test_restart_one_camera_does_not_stop_the_other(self) -> None:
        manager = make_started_manager()
        original_zero = manager.workers[0]
        original_one = manager.workers[1]
        manager.restart(0)
        self.assertTrue(original_zero.stopped)
        self.assertFalse(original_one.stopped)
        self.assertIs(original_one, manager.workers[1])

    def test_health_contains_frame_age_and_last_error(self) -> None:
        manager = make_started_manager(now=20.0)
        manager.workers[0].result = (4, frame(), 18.5, "")
        status = manager.statuses()[0]
        self.assertAlmostEqual(1.5, status.frame_age_sec)
        self.assertTrue(status.ready)

    def test_close_stops_each_worker_once(self) -> None:
        manager = make_started_manager()
        manager.close()
        self.assertEqual([1, 1], [worker.stop_count for worker in manager.created])
```

The injected `sleep` is an async callable, so no test waits in real time.

- [ ] **Step 2: Run and verify the module is missing**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_camera_manager -v
```

Expected: import failure for `congyin_detector.camera_manager`.

- [ ] **Step 3: Make worker shutdown idempotent**

In `CameraWorker`, guard thread start and stop with `_started`; calling `stop()` twice must not join an unstarted thread or release another worker's `Camera`. A restarted camera is represented by a new `CameraWorker`, never by trying to start an already-used Python thread.

- [ ] **Step 4: Implement `CameraManager`**

Use these data contracts:

```python
import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from .capture import CameraWorker
from .config import CameraConfig

@dataclass(frozen=True, slots=True)
class CameraStatus:
    index: int
    ready: bool
    sequence: int
    captured_at: float
    frame_age_sec: float
    last_error: str

class CameraManager:
    def __init__(
        self,
        config: CameraConfig,
        worker_factory: Callable[[CameraConfig], CameraWorker] = CameraWorker,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.workers: dict[int, CameraWorker] = {}
        self._worker_factory = worker_factory
        self._sleep = sleep
        self._clock = clock
        self._ttl_sec = max(5.0, config.reconnect_sec * 2)

    async def start_all(self) -> None:
        indexes = list(self.config.indexes)
        for position, camera_index in enumerate(indexes):
            self._start(camera_index)
            if position + 1 < len(indexes) and self.config.startup_stagger_sec > 0:
                await self._sleep(self.config.startup_stagger_sec)

    def _start(self, camera_index: int) -> None:
        camera_config = self.config.model_copy(update={"index": camera_index})
        worker = self._worker_factory(camera_config)
        self.workers[camera_index] = worker
        worker.start()

    def restart(self, camera_index: int) -> None:
        if camera_index not in self.config.indexes:
            raise ValueError(f"未管理摄像头 #{camera_index}")
        previous = self.workers.pop(camera_index, None)
        if previous is not None:
            previous.stop()
        self._start(camera_index)

    def snapshots(
        self,
    ) -> dict[int, tuple[int, np.ndarray | None, float, str]]:
        return {index: worker.snapshot() for index, worker in self.workers.items()}

    def active_indexes(self, ttl_sec: float | None = None) -> list[int]:
        now = self._clock()
        ttl = self._ttl_sec if ttl_sec is None else ttl_sec
        return sorted(
            index
            for index, (sequence, frame, captured_at, _error) in self.snapshots().items()
            if sequence > 0 and frame is not None and now - captured_at <= ttl
        )

    def statuses(self) -> dict[int, CameraStatus]:
        now = self._clock()
        result: dict[int, CameraStatus] = {}
        for index, (sequence, frame, captured_at, error) in self.snapshots().items():
            age = max(0.0, now - captured_at)
            result[index] = CameraStatus(
                index=index,
                ready=sequence > 0 and frame is not None and age <= self._ttl_sec,
                sequence=sequence,
                captured_at=captured_at,
                frame_age_sec=age,
                last_error=error,
            )
        return result

    def close(self) -> None:
        workers = list(self.workers.values())
        self.workers.clear()
        for worker in workers:
            worker.stop()
```

`start_all` iterates only `config.indexes`, creates each worker from a per-index `model_copy`, starts it, and awaits `startup_stagger_sec` only between workers. `restart(index)` rejects unmanaged indexes, stops only the selected worker, creates its replacement, and starts it. No manager method calls `probe_cameras`.

- [ ] **Step 5: Run manager and full tests**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_camera_manager -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
```

Expected: all camera isolation tests pass.

- [ ] **Step 6: Commit camera management**

```powershell
git add detector/congyin_detector/capture.py detector/congyin_detector/camera_manager.py detector/tests/test_camera_manager.py
git commit -m "feat: isolate fixed camera lifecycles"
```

### Task 5: Add tray commands and a non-recreating preview

**Files:**
- Create: `detector/congyin_detector/tray.py`
- Create: `detector/congyin_detector/preview.py`
- Create: `detector/tests/test_tray.py`
- Create: `detector/tests/test_preview.py`
- Modify: `detector/requirements.txt`
- Modify: `detector/pyproject.toml`

- [ ] **Step 1: Write failing tray command tests**

Test a UI-free command queue rather than starting the Windows notification area during unit tests:

```python
class TrayCommandQueueTests(unittest.TestCase):
    def test_callbacks_only_enqueue_commands(self) -> None:
        queue = TrayCommandQueue()
        queue.request(TrayCommand(TrayAction.RESTART_CAMERA, camera_index=1))
        self.assertEqual(
            [TrayCommand(TrayAction.RESTART_CAMERA, camera_index=1)], queue.drain()
        )

    def test_drain_is_destructive_and_preserves_order(self) -> None:
        queue = TrayCommandQueue()
        queue.request(TrayCommand(TrayAction.SHOW_PREVIEW))
        queue.request(TrayCommand(TrayAction.EXIT))
        self.assertEqual(2, len(queue.drain()))
        self.assertEqual([], queue.drain())
```

- [ ] **Step 2: Write failing preview lifecycle tests**

Patch the module's `cv2` functions. Cover default hidden state, explicit show, title-bar closure, and the absence of a second `imshow` until another show command:

```python
def test_title_bar_close_hides_without_recreating(self) -> None:
    preview = PreviewController(initially_visible=True)
    with patch("congyin_detector.preview.cv2") as cv2:
        cv2.getWindowProperty.return_value = 0.0
        preview.render(np.zeros((16, 16, 3), dtype=np.uint8))
        preview.render(np.zeros((16, 16, 3), dtype=np.uint8))
        self.assertFalse(preview.visible)
        cv2.imshow.assert_called_once()

def test_hiding_preview_does_not_request_application_exit(self) -> None:
    preview = PreviewController(initially_visible=True)
    preview.hide()
    self.assertFalse(preview.visible)
    self.assertFalse(preview.exit_requested)
```

- [ ] **Step 3: Run and verify both modules are missing**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_tray detector.tests.test_preview -v
```

Expected: import failures for `tray` and `preview`.

- [ ] **Step 4: Implement the command queue and tray adapter**

Define:

```python
class TrayAction(Enum):
    SHOW_PREVIEW = auto()
    HIDE_PREVIEW = auto()
    RESTART_CAMERA = auto()
    OPEN_LOGS = auto()
    EXIT = auto()

@dataclass(frozen=True, slots=True)
class TrayCommand:
    action: TrayAction
    camera_index: int | None = None
```

`TrayCommandQueue` wraps `queue.SimpleQueue`; `drain()` repeatedly uses `get_nowait()`. `TrayController.start()` lazily imports `pystray` and Pillow, creates a small in-memory blue/green icon, and starts `Icon.run_detached()`. Menu callbacks only call `request`; they never call OpenCV or camera APIs. Dynamic Camera 0/1 text comes from immutable `CameraStatus` copies passed through `update_statuses`. If initialization raises, log once and allow the detector to keep running headlessly.

- [ ] **Step 5: Implement preview lifecycle**

`PreviewController` owns `visible`, `window_created`, `exit_requested` and the constant window name `Congyin Reminder`. `render(frame)` returns immediately when hidden. When visible it calls `namedWindow` only if needed, then `imshow`, `waitKey(1)` and `getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)`. Q/Esc sets `exit_requested=True`; an invisible property calls `hide()` only. `show()` changes state but does not construct the OpenCV window until the next available mosaic arrives.

- [ ] **Step 6: Add tray dependencies**

Add the same bounds to both dependency files:

```text
pystray>=0.19,<1
Pillow>=10,<13
```

- [ ] **Step 7: Install dependencies and run tests**

```powershell
& .\detector\.venv\Scripts\python.exe -m pip install -r detector/requirements.txt
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_tray detector.tests.test_preview -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
```

Expected: the command ordering and preview non-recreation tests pass; no tray icon is created by tests.

- [ ] **Step 8: Commit the desktop lifecycle slice**

```powershell
git add detector/congyin_detector/tray.py detector/congyin_detector/preview.py detector/tests/test_tray.py detector/tests/test_preview.py detector/requirements.txt detector/pyproject.toml
git commit -m "feat: add tray-managed preview lifecycle"
```

### Task 6: Integrate time-based batching, tray commands and failure isolation

**Files:**
- Create: `detector/congyin_detector/scheduler.py`
- Create: `detector/tests/test_scheduler.py`
- Modify: `detector/main.py:49-313`

- [ ] **Step 1: Write failing inference scheduler tests**

```python
class InferenceSchedulerTests(unittest.TestCase):
    def test_five_hz_is_independent_of_camera_frame_count(self) -> None:
        scheduler = InferenceScheduler(target_fps=5)
        self.assertTrue(scheduler.ready(10.0))
        scheduler.mark_started(10.0)
        self.assertFalse(scheduler.ready(10.19))
        self.assertTrue(scheduler.ready(10.20))

    def test_failed_or_slow_cycle_does_not_create_a_backlog(self) -> None:
        scheduler = InferenceScheduler(target_fps=5)
        scheduler.mark_started(2.0)
        scheduler.mark_started(3.0)
        self.assertFalse(scheduler.ready(3.1))
        self.assertTrue(scheduler.ready(3.2))
```

- [ ] **Step 2: Run and verify the scheduler module is missing**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_scheduler -v
```

Expected: import failure for `congyin_detector.scheduler`.

- [ ] **Step 3: Implement the monotonic scheduler**

```python
class InferenceScheduler:
    def __init__(self, target_fps: float) -> None:
        self.interval_sec = 1.0 / target_fps
        self.last_started_at = float("-inf")

    def ready(self, now: float) -> bool:
        return now - self.last_started_at >= self.interval_sec

    def mark_started(self, now: float) -> None:
        self.last_started_at = now
```

- [ ] **Step 4: Replace loose worker dictionaries with `CameraManager`**

At startup instantiate the manager and `await manager.start_all()`. Remove periodic runtime `probe_cameras`; keep it only behind `--list-cameras`. Use manager snapshots to update latest frames and manager statuses for heartbeat/tray display. In `finally`, call `manager.close()` once.

- [ ] **Step 5: Replace sequential per-camera inference with one batch task**

The asynchronous worker becomes:

```python
async def infer_all(
    frames: dict[int, np.ndarray], timestamp: float
) -> tuple[float, dict[int, InferenceResult]]:
    results = await asyncio.to_thread(inference.infer_batch, frames, timestamp)
    return timestamp, results
```

Schedule only when `scheduler.ready(now)`, at least one current frame exists, and no inference task is active. Call `scheduler.mark_started(now)` immediately before task creation. If the task raises, log the exception, call `engine.mark_unavailable()` only when no valid result has arrived within `max(5.0, 2 / target_fps)`, and retry on the next eligible tick. Do not convert an empty/failed batch into an away observation.

- [ ] **Step 6: Route tray commands in the asyncio loop**

For every drained command:

```python
if command.action is TrayAction.SHOW_PREVIEW:
    preview.show()
elif command.action is TrayAction.HIDE_PREVIEW:
    preview.hide()
elif command.action is TrayAction.RESTART_CAMERA and command.camera_index is not None:
    manager.restart(command.camera_index)
    last_sequences.pop(command.camera_index, None)
    latest_frames.pop(command.camera_index, None)
    last_results.pop(command.camera_index, None)
elif command.action is TrayAction.OPEN_LOGS:
    os.startfile(log_dir)
elif command.action is TrayAction.EXIT:
    stop_requested = True
```

Update tray statuses after snapshot collection. A restart clears only that camera's cached frames. `stop_requested` or `preview.exit_requested` leaves the main loop; hiding the preview does neither.

- [ ] **Step 7: Add persistent detector logging**

Resolve `detector/logs` from the config path, create it, and add a UTF-8 `RotatingFileHandler` named `detector.log` with 2 MiB files and three backups. Console logging remains enabled. Pass the directory to `run` so the tray's Open Logs command uses the same resolved path.

- [ ] **Step 8: Run automated integration checks**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_scheduler -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
& .\detector\.venv\Scripts\python.exe detector/main.py --help
& .\detector\.venv\Scripts\python.exe detector/main.py --list-cameras
```

Expected: all tests pass, help lists the existing command-line switches, and camera listing terminates without starting the tray or detector service.

- [ ] **Step 9: Commit runtime integration**

```powershell
git add detector/congyin_detector/scheduler.py detector/tests/test_scheduler.py detector/main.py
git commit -m "feat: integrate managed dual-camera runtime"
```

### Task 7: Test the native reaction contract in pure C#

**Files:**
- Create: `CongyinReminderMod/ReminderRoute.cs`
- Create: `CongyinReminderMod/NativeReactionInvoker.cs`
- Create: `CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj`
- Create: `CongyinReminderMod.Tests/ReminderRouteTests.cs`
- Create: `CongyinReminderMod.Tests/NativeReactionInvokerTests.cs`

- [ ] **Step 1: Create the C# test project**

Use a net8.0 xUnit project that links the two pure production files rather than referencing the Unity project:

```xml
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net8.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <IsPackable>false</IsPackable>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="Microsoft.NET.Test.Sdk" Version="17.11.1" />
    <PackageReference Include="xunit" Version="2.9.2" />
    <PackageReference Include="xunit.runner.visualstudio" Version="2.8.2">
      <PrivateAssets>all</PrivateAssets>
    </PackageReference>
    <Compile Include="..\CongyinReminderMod\ReminderRoute.cs" Link="ReminderRoute.cs" />
    <Compile Include="..\CongyinReminderMod\NativeReactionInvoker.cs" Link="NativeReactionInvoker.cs" />
  </ItemGroup>
</Project>
```

- [ ] **Step 2: Write failing route tests**

```csharp
public sealed class ReminderRouteTests
{
    [Theory]
    [InlineData("phone")]
    [InlineData("lying")]
    public void NativeClickIsLimitedToSlackingBehaviors(string behavior) =>
        Assert.True(ReminderRoute.ShouldTryNativeClick(behavior));

    [Theory]
    [InlineData("away")]
    [InlineData("sit_too_long")]
    [InlineData("unknown")]
    public void OtherBehaviorsUseLegacyFeedback(string behavior) =>
        Assert.False(ReminderRoute.ShouldTryNativeClick(behavior));
}
```

- [ ] **Step 3: Write failing reflection contract tests**

Create a fake facility with `bool ReactionReady(FakeReactionType)` and record the received enum. Verify the named `Click` member, true/false propagation, rejection when the enum lacks `Click` even if another member has value `0`, rejection of a wrong signature, and conversion of a thrown target exception into `false` plus a non-empty error string.

```csharp
[Fact]
public void InvokesReactionReadyWithClickEnumMember()
{
    var target = new FakeFacility { Result = true };
    var accepted = NativeReactionInvoker.TryInvoke(target.GetType(), target, out var error);
    Assert.True(accepted);
    Assert.Equal(FakeReactionType.Click, target.Received);
    Assert.Equal(string.Empty, error);
}
```

- [ ] **Step 4: Run and verify compilation fails because production files are absent**

```powershell
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
```

Expected: compilation failure for missing linked files/types.

- [ ] **Step 5: Implement the pure policy and reflection invoker**

`ReminderRoute.ShouldTryNativeClick` returns true only for ordinal string equality with `phone` or `lying`.

`NativeReactionInvoker.TryInvoke(Type facilityType, object target, out string error)` selects exactly one instance method named `ReactionReady` whose return type is `bool` and whose single parameter is an enum. It requires an ordinally named `Click` member, parses that member by name, invokes the method, and returns the bool result. A missing `Click` member is rejected even if another member has underlying value `0`. Missing/ambiguous methods, enum parsing failures, null results and invocation exceptions return false; exceptions unwrap `TargetInvocationException.InnerException` into `error`.

- [ ] **Step 6: Run C# contract tests**

```powershell
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
```

Expected: every route and reflection contract test passes.

- [ ] **Step 7: Commit the pure contracts**

```powershell
git add CongyinReminderMod/ReminderRoute.cs CongyinReminderMod/NativeReactionInvoker.cs CongyinReminderMod.Tests
git commit -m "test: define native click reaction contract"
```

### Task 8: Integrate native click feedback and disable debug hotkey polling

**Files:**
- Create: `CongyinReminderMod/NativeClickReactionBridge.cs`
- Modify: `CongyinReminderMod/ReminderPlayer.cs:12-53`
- Modify: `CongyinReminderMod/ModSettings.cs:8-69`
- Modify: `CongyinReminderMod/Plugin.cs:25-76`

- [ ] **Step 1: Implement the Unity adapter**

`NativeClickReactionBridge` owns `ManualLogSource`, cached `Type`/`MethodInfo` metadata, last failure text/time, and exposes `bool TryReact()`. Resolve only the exact type name `Bulbul.FacilityClickHeroine` across loaded assemblies. Find the current live instance with `UnityEngine.Object.FindObjectOfType(type)` on every call because scene transitions can replace it. Delegate signature validation and invocation to `NativeReactionInvoker`.

Rate-limit identical warnings to once per 30 seconds using `Time.realtimeSinceStartup`; log successful metadata resolution once. Never call `RoomGameManager`, `HeroineAI`, or mutate a field in the game's state machine.

- [ ] **Step 2: Route reminders through the native bridge with fallback**

Construct `_nativeClick` in `ReminderPlayer`. Keep overlay assignment and logging before feedback. Replace unconditional custom animation/voice with:

```csharp
if (ReminderRoute.ShouldTryNativeClick(message.Behavior) && _nativeClick.TryReact())
    return;

_bridge.TryTriggerAnimation(message.Behavior);
if (!_bridge.TryPlayVoice(message.Behavior))
{
    var path = ResolveAudioPath(_settings.AudioFor(message.Behavior));
    if (path != null)
        _owner.StartCoroutine(PlayAudio(path));
    else
        PlayFallbackChime();
}
```

This preserves text for every event, suppresses extra sound only after native `true`, and uses the existing fallback for native false/error.

- [ ] **Step 3: Add and apply the debug-hotkey master switch**

Bind:

```csharp
EnableDebugHotkeys = config.Bind(
    "调试", "EnableHotkeys", false,
    "启用 F8 测试提醒和 F9 视频布局重置；正常使用保持关闭");
```

Gate both existing calls:

```csharp
if (_settings.EnableDebugHotkeys.Value && Input.GetKeyDown(_settings.TestKey.Value))
{
    _player.Handle(new ServerMessage
    {
        Type = "event",
        Event = "slacking_detected",
        Behavior = "phone",
        Confidence = 1f,
        DurationSec = 10f
    });
}
if (_settings.EnableDebugHotkeys.Value && Input.GetKeyDown(_settings.ResetVideoLayoutKey.Value))
    _videoCall?.ResetLayout();
```

Update the startup log so it states whether debug hotkeys are enabled. Do not add any system keyboard hooks or global shortcuts.

- [ ] **Step 4: Run pure tests and build against the installed game**

```powershell
$gameRoot = 'D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story'
$managed = Join-Path $gameRoot 'Chill With You_Data\Managed'
$bepInEx = Join-Path $gameRoot 'BepInEx'
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
dotnet build CongyinReminderMod/CongyinReminderMod.csproj -c Release -p:BepInExDir="$bepInEx" -p:GameManagedDir="$managed"
```

Expected: tests pass; build completes with 0 warnings and 0 errors.

- [ ] **Step 5: Commit the Mod integration**

```powershell
git add CongyinReminderMod/NativeClickReactionBridge.cs CongyinReminderMod/ReminderPlayer.cs CongyinReminderMod/ModSettings.cs CongyinReminderMod/Plugin.cs
git commit -m "feat: use native heroine click feedback"
```

### Task 9: Make deployment recoverable and document operation

**Files:**
- Modify: `scripts/build_and_deploy_mod.ps1`
- Modify: `deploy.sh`
- Modify: `README.md`

- [ ] **Step 1: Add a PowerShell deployment backup**

Immediately before copying the new DLL, create a timestamped directory below `BepInEx/plugins/CongyinReminder/backups`. Copy the installed DLL when present and copy `BepInEx/config/com.lofi.congyin-reminder.cfg` when present. Use explicit resolved paths and `Copy-Item`; do not delete older backups.

Print the exact backup directory after deployment. If either source does not exist, continue because first installation has nothing to preserve.

- [ ] **Step 2: Mirror the backup in `deploy.sh`**

Use `date +%Y%m%d-%H%M%S`, create `$DESTINATION/backups/$timestamp`, and conditionally `cp` the installed DLL and config before overwrite. Keep all source/destination variables quoted.

- [ ] **Step 3: Rewrite the operating documentation**

Update `README.md` to state:

- startup defaults to camera indexes 0 and 1, staggered by 1.5 seconds; `--list-cameras` remains a manual discovery command;
- the tray controls preview visibility, individual camera restart, log folder and detector exit;
- title-bar X hides only the desktop preview while WebSocket, camera capture, inference and game video continue;
- Detect uses `yolo11s.pt` at 832/0.20, Pose uses `yolov8n-pose.pt` at 640/0.35, two cameras target 5 Hz and CUDA uses FP16;
- strong evidence uses the 10-second/0.70 window and weak upper-body evidence uses the 18-second/0.80 window;
- native click feedback is only for phone/lying and automatically falls back to the current sound path;
- F8/F9 are disabled unless `[调试] EnableHotkeys = true`;
- rollback uses the timestamped DLL/config backup and `yolov8n.pt` can be selected in YAML if the new Detect model is incompatible.

Replace outdated claims about periodic auto-discovery and the old single `image_size/confidence/infer_every_n_frames` tuning workflow.

- [ ] **Step 4: Run static checks and tests**

```powershell
git diff --check
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
```

Expected: no whitespace errors and all automated tests pass.

- [ ] **Step 5: Commit deployment and documentation**

```powershell
git add scripts/build_and_deploy_mod.ps1 deploy.sh README.md
git commit -m "docs: document reliable dual-camera operation"
```

### Task 10: Verify, deploy, launch and perform acceptance

**Files:**
- Verify only: all source and test files from Tasks 1-9
- Deploy to: `D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story\BepInEx\plugins\CongyinReminder`
- Read logs from: `detector/logs/detector.log` and the game's `BepInEx/LogOutput.log`

- [ ] **Step 1: Run the complete automated verification from a clean process state**

Close only detector/game processes started for this project after identifying them by executable path. Then run:

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .\scripts\build_and_deploy_mod.ps1 -GameRoot 'D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --check
```

Expected: Python and C# tests pass, Mod build reports 0 warnings/0 errors, deployment prints its backup path, and `git diff --check` prints nothing.

- [ ] **Step 2: Confirm model/device startup before launching the game**

Start the detector through `scripts/run_detector.ps1`. From `detector/logs/detector.log`, verify both fixed indexes attempt startup once, attempts are about 1.5 seconds apart, device is the RTX 5060 CUDA device, Detect is YOLO11s, Pose is YOLOv8n-pose, and no recurring 0..9 probe appears.

- [ ] **Step 3: Verify tray and preview lifecycle using only the mouse**

Use the tray to show preview, close it with title-bar X, wait 30 seconds, and reopen it. Confirm heartbeats and game video remain live while hidden. Restart Camera 0 and verify Camera 1 remains current; repeat in reverse. Open the log directory from the tray, then leave preview hidden for the keyboard test.

- [ ] **Step 4: Launch the installed game and verify Mod load**

```powershell
Start-Process -FilePath 'D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story\Chill With You.exe' -WorkingDirectory 'D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story'
```

Inspect `BepInEx/LogOutput.log` for the Mod version, WebSocket connection, and absence of repeated reflection or input errors.

- [ ] **Step 5: Verify reminder routing**

Temporarily lower time thresholds only through a copied acceptance config. Trigger phone and lying; each must display text and start the same complete native reaction path as clicking Satone, without an extra chime after native success. Trigger away and sit-too-long; each must retain text plus the existing sound. Trigger phone during a story/animation state where `ReactionReady` returns false and confirm the fallback sound plays without freezing the game.

- [ ] **Step 6: Run the phone accuracy acceptance**

Restore formal thresholds. Hold a phone clearly at chest or face level for ten independent trials, returning to three or more explicit negative samples between trials. Record trigger latency from the detector log. Pass condition: at least 8 of 10 trials trigger within 20 seconds. Then sit normally for 20 minutes without using a phone. Pass condition: zero `phone` events.

- [ ] **Step 7: Run the 30-minute keyboard/USB isolation acceptance**

With OsmoAction6 and the integrated camera active, preview hidden, game and Mod running, type continuously in a normal Windows application at regular intervals for 30 minutes. Pass condition: the external keyboard never requires reconnection. If it fails, use the tray and mouse to run and record the first failing row of this matrix: Camera 0 only; Camera 1 only; both hidden; both visible; both hidden plus game/Mod. Do not claim a software root cause until one row reproduces consistently.

- [ ] **Step 8: Restore production settings and capture evidence**

Restore `detector/config.yaml`, ensure `[调试] EnableHotkeys = false`, keep recording disabled, and restart detector/game once. Save the automated test output, detector log excerpt, BepInEx load excerpt, phone trial table and keyboard matrix outcome in the handoff response. Report any failed acceptance criterion explicitly with its rollback path.
