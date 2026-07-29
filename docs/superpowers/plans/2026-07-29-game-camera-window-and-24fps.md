# Game Camera Windows and 24 FPS Stream Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` (recommended) or `executing-plans` to implement this plan task-by-task. Use `test-driven-development` for every behavior change and `verification-before-completion` before any completion claim.

**Goal:** 把游戏内每路摄像头画面提升到目标 24 FPS，并让 Camera 0/1 能分别通过标题栏移动、通过右下角手柄按 16:9 缩放，同时显示各自实际接收 FPS。

**Architecture:** 检测端把每路摄像头的待发送槽限制为一张最新帧，按独立限速器挑选最多 24 FPS 的帧，并在单独 asyncio 任务中执行 JPEG 编码与 WebSocket 发送；主循环不等待视频任务，因此 5 FPS 推理调度不被视频背压阻塞。Mod 继续通过 `ConcurrentDictionary<int, CameraFrame>` 丢弃旧帧。Unity 无关的矩形几何、每路布局状态和滑动窗口 FPS 计算提取为纯 C# 类并由 xUnit 测试，`VideoCallOverlay` 只负责 IMGUI 输入和纹理显示。

**Tech Stack:** Python 3.12、OpenCV、asyncio、`unittest`；C# netstandard2.1/net8、BepInEx 5、Unity IMGUI、xUnit；PowerShell 部署。

**Design source:** `docs/superpowers/specs/2026-07-29-phone-overlap-and-game-camera-design.md`

---

## File map

- Modify `detector/congyin_detector/config.py`: change stream default to 24 FPS and upper bound to 30.
- Modify `detector/config.yaml`: publish `video_stream.fps: 24` while retaining width 640 and quality 72.
- Modify `detector/congyin_detector/video_stream.py`: add a per-camera rate limiter and one-slot latest-frame buffer.
- Modify `detector/tests/test_config.py`: cover the new default and 30 FPS bound.
- Modify `detector/tests/test_video_stream.py`: cover per-camera rate limiting and no catch-up backlog.
- Modify `detector/main.py`: use the limiter and rate-limit JPEG failure logs.
- Create `CongyinReminderMod/CameraWindowGeometry.cs`: pure 16:9 resize, screen fitting, and per-camera layout state.
- Create `CongyinReminderMod/FrameRateTracker.cs`: pure sliding-window received-FPS calculation.
- Create `CongyinReminderMod.Tests/CameraWindowGeometryTests.cs`: geometry, independent windows, and reset tests.
- Create `CongyinReminderMod.Tests/FrameRateTrackerTests.cs`: actual FPS and stale-stream tests.
- Modify `CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj`: link the two pure production files.
- Modify `CongyinReminderMod/VideoCallOverlay.cs`: integrate move/resize handle/layout state/FPS title.
- Modify `README.md`: document 24 FPS, game-only interaction, reset behavior, and performance rollback.
- Build/deploy with `scripts/build_and_deploy_mod.ps1`; do not edit the deployment script for this feature.

### Task 1: Set the stream contract to 24 FPS and add a per-camera limiter

**Files:**

- Modify: `detector/tests/test_config.py:8-47`
- Modify: `detector/tests/test_video_stream.py:1-28`
- Modify: `detector/congyin_detector/config.py:113-117`
- Modify: `detector/congyin_detector/video_stream.py:1-45`
- Modify: `detector/config.yaml:48-52`

- [ ] **Step 1: Write failing configuration tests**

Add to `ConfigTests`:

```python
def test_video_stream_defaults_to_twenty_four_fps(self) -> None:
    stream = AppConfig().video_stream

    self.assertEqual(24, stream.fps)
    self.assertEqual(72, stream.jpeg_quality)
    self.assertEqual(640, stream.max_width)

def test_video_stream_accepts_thirty_but_rejects_more(self) -> None:
    self.assertEqual(
        30,
        AppConfig.model_validate({"video_stream": {"fps": 30}}).video_stream.fps,
    )
    with self.assertRaises(ValueError):
        AppConfig.model_validate({"video_stream": {"fps": 30.1}})
```

- [ ] **Step 2: Write failing rate-limiter tests**

Extend the import in `test_video_stream.py`:

```python
from congyin_detector.video_stream import (
    LatestFrameBuffer,
    LatestFrameRateLimiter,
    decode_camera_frame,
    encode_camera_frame,
)
```

Add:

```python
class LatestFrameRateLimiterTests(unittest.TestCase):
    def test_each_camera_is_limited_independently_at_twenty_four_fps(self) -> None:
        limiter = LatestFrameRateLimiter(24)

        self.assertTrue(limiter.claim(0, 10.0))
        self.assertTrue(limiter.claim(1, 10.0))
        self.assertFalse(limiter.claim(0, 10.03))
        self.assertTrue(limiter.claim(0, 10.0 + 1 / 24))
        self.assertFalse(limiter.claim(1, 10.03))

    def test_slow_cycle_does_not_create_catch_up_slots(self) -> None:
        limiter = LatestFrameRateLimiter(24)

        self.assertTrue(limiter.claim(0, 1.0))
        self.assertTrue(limiter.claim(0, 2.0))
        self.assertFalse(limiter.claim(0, 2.01))
        self.assertTrue(limiter.claim(0, 2.0 + 1 / 24))

    def test_forget_allows_restarted_camera_to_send_immediately(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        limiter.claim(3, 5.0)

        limiter.forget(3)

        self.assertTrue(limiter.claim(3, 5.01))

    def test_latest_frame_buffer_overwrites_instead_of_queueing_history(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        old_frame = np.zeros((2, 2, 3), dtype=np.uint8)
        newest_frame = np.ones((2, 2, 3), dtype=np.uint8)
        buffer.put(0, old_frame)
        buffer.put(0, newest_frame)

        selected = buffer.take_ready(limiter, 10.0)

        self.assertIs(newest_frame, selected[0])
        self.assertEqual({}, buffer.take_ready(limiter, 11.0))

    def test_busy_sender_keeps_only_one_pending_frame_per_camera(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        camera0_latest = np.full((1, 1, 3), 3, dtype=np.uint8)
        camera1_latest = np.full((1, 1, 3), 7, dtype=np.uint8)
        for value in range(4):
            buffer.put(0, np.full((1, 1, 3), value, dtype=np.uint8))
        buffer.put(1, camera1_latest)

        selected = buffer.take_ready(limiter, 20.0)

        self.assertTrue(np.array_equal(camera0_latest, selected[0]))
        self.assertIs(camera1_latest, selected[1])
```

- [ ] **Step 3: Run and observe the expected failures**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_config detector.tests.test_video_stream -v
```

Expected: the stream default assertion fails and `LatestFrameRateLimiter`/`LatestFrameBuffer` cannot be imported.

- [ ] **Step 4: Change the validated stream default**

Replace `VideoStreamConfig.fps` with:

```python
fps: float = Field(24, ge=1, le=30)
```

Set the formal YAML to:

```yaml
video_stream:
  enabled: true
  fps: 24
  jpeg_quality: 72
  max_width: 640
```

Do not change `camera.fps: 30` or `model.target_fps: 5`.

- [ ] **Step 5: Implement the latest-frame limiter**

Add above `encode_camera_frame` in `video_stream.py`:

```python
class LatestFrameRateLimiter:
    def __init__(self, target_fps: float) -> None:
        self.interval_sec = 1.0 / target_fps
        self._last_claimed_at: dict[int, float] = {}

    def claim(self, camera_index: int, now: float) -> bool:
        last = self._last_claimed_at.get(camera_index, float("-inf"))
        if now - last + 1e-9 < self.interval_sec:
            return False
        self._last_claimed_at[camera_index] = now
        return True

    def forget(self, camera_index: int) -> None:
        self._last_claimed_at.pop(camera_index, None)


class LatestFrameBuffer:
    def __init__(self) -> None:
        self._frames: dict[int, np.ndarray] = {}

    def put(self, camera_index: int, frame: np.ndarray) -> None:
        self._frames[camera_index] = frame

    def take_ready(
        self, limiter: LatestFrameRateLimiter, now: float
    ) -> dict[int, np.ndarray]:
        selected: dict[int, np.ndarray] = {}
        for camera_index in sorted(self._frames):
            if not limiter.claim(camera_index, now):
                continue
            selected[camera_index] = self._frames.pop(camera_index)
        return selected

    def discard(self, camera_index: int) -> None:
        self._frames.pop(camera_index, None)

    def clear(self) -> None:
        self._frames.clear()
```

The limiter records only the most recent claimed send start; it never stores missed deadlines. The buffer has exactly one dictionary slot per camera, so a new capture overwrites any unsent older capture. A one-second stall therefore permits one current frame per camera, not 24 catch-up frames.

- [ ] **Step 6: Run focused tests and commit**

```powershell
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_config detector.tests.test_video_stream -v
git add detector/congyin_detector/config.py detector/congyin_detector/video_stream.py detector/tests/test_config.py detector/tests/test_video_stream.py detector/config.yaml
git commit -m "feat: configure latest-frame video streaming at 24 fps"
```

Expected: 24 and 30 load, 30.1 is rejected, and each camera has independent no-backlog timing with one pending latest frame.

### Task 2: Extract pure 16:9 geometry and session layout state

**Files:**

- Create: `CongyinReminderMod/CameraWindowGeometry.cs`
- Create: `CongyinReminderMod.Tests/CameraWindowGeometryTests.cs`
- Modify: `CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj:9-17`

- [ ] **Step 1: Link the not-yet-created production file into the test project**

Add to the existing `<ItemGroup>`:

```xml
<Compile Include="..\CongyinReminderMod\CameraWindowGeometry.cs" Link="CameraWindowGeometry.cs" />
```

- [ ] **Step 2: Write failing geometry and independent-state tests**

Create `CameraWindowGeometryTests.cs`:

```csharp
using Xunit;

namespace CongyinReminderMod;

public sealed class CameraWindowGeometryTests
{
    private const float ChromeHeight = 27f;

    [Fact]
    public void BottomRightDragUsesDominantDeltaAndKeepsSixteenByNine()
    {
        var start = new CameraWindowRect(100f, 80f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, 160f, 20f, 1920f, 1080f, 100f, ChromeHeight);

        Assert.Equal(480f, resized.Width, 3);
        Assert.Equal(270f, resized.Height, 3);
        Assert.Equal(16f / 9f, resized.Width / resized.Height, 3);
        Assert.Equal(100f, resized.X);
        Assert.Equal(80f, resized.Y);
    }

    [Fact]
    public void ResizeCannotGoBelowOneHundredPixelContentHeight()
    {
        var start = new CameraWindowRect(100f, 80f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, -1000f, -1000f, 1920f, 1080f, 100f, ChromeHeight);

        Assert.Equal(127f, resized.Height, 3);
        Assert.Equal(127f * 16f / 9f, resized.Width, 3);
    }

    [Fact]
    public void OversizeWindowIsFittedAndPositionedInsideScreen()
    {
        var start = new CameraWindowRect(700f, 500f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, 2000f, 2000f, 800f, 600f, 100f, ChromeHeight);

        Assert.True(resized.X >= 0f);
        Assert.True(resized.Y >= 0f);
        Assert.True(resized.Right <= 800f);
        Assert.True(resized.Bottom <= 600f);
        Assert.Equal(16f / 9f, resized.Width / resized.Height, 3);
    }

    [Fact]
    public void CameraAdjustmentsAreIndependentAndResetClearsOverrides()
    {
        var state = new CameraWindowLayoutState();
        var camera0Default = new CameraWindowRect(10f, 10f, 320f, 180f);
        var camera1Default = new CameraWindowRect(350f, 10f, 320f, 180f);
        var camera0Adjusted = new CameraWindowRect(50f, 60f, 480f, 270f);

        state.Store(0, camera0Adjusted, manuallyAdjusted: true);
        var camera0 = state.Resolve(0, camera0Default, 1920f, 1080f, 100f, ChromeHeight);
        var camera1 = state.Resolve(1, camera1Default, 1920f, 1080f, 100f, ChromeHeight);

        Assert.Equal(480f, camera0.Width);
        Assert.Equal(350f, camera1.X);
        Assert.False(state.IsManual(1));

        state.Reset();
        camera0 = state.Resolve(0, camera0Default, 1920f, 1080f, 100f, ChromeHeight);
        Assert.Equal(10f, camera0.X);
        Assert.Equal(320f, camera0.Width);
        Assert.False(state.IsManual(0));
    }
}
```

- [ ] **Step 3: Run and verify the missing file/type failure**

```powershell
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
```

Expected: build fails because `CameraWindowGeometry.cs` does not yet exist.

- [ ] **Step 4: Implement the pure geometry and layout state**

Create `CameraWindowGeometry.cs`:

```csharp
using System;
using System.Collections.Generic;

namespace CongyinReminderMod
{
    internal readonly struct CameraWindowRect
    {
        public float X { get; }
        public float Y { get; }
        public float Width { get; }
        public float Height { get; }
        public float Right => X + Width;
        public float Bottom => Y + Height;

        public CameraWindowRect(float x, float y, float width, float height)
        {
            X = x;
            Y = y;
            Width = width;
            Height = height;
        }
    }

    internal static class CameraWindowGeometry
    {
        public const float AspectRatio = 16f / 9f;

        public static CameraWindowRect ResizeFromBottomRight(
            CameraWindowRect start,
            float dragDeltaX,
            float dragDeltaY,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            var widthDeltaFromY = dragDeltaY * AspectRatio;
            var dominantDelta = Math.Abs(dragDeltaX) >= Math.Abs(widthDeltaFromY)
                ? dragDeltaX
                : widthDeltaFromY;
            var requested = new CameraWindowRect(
                start.X,
                start.Y,
                start.Width + dominantDelta,
                (start.Width + dominantDelta) / AspectRatio);
            return FitToScreen(
                requested,
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight);
        }

        public static CameraWindowRect FitToScreen(
            CameraWindowRect rect,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            var safeScreenWidth = Math.Max(1f, screenWidth);
            var safeScreenHeight = Math.Max(1f, screenHeight);
            var maximumWidth = Math.Min(
                safeScreenWidth,
                safeScreenHeight * AspectRatio);
            var preferredMinimumWidth = Math.Max(
                1f,
                minContentHeight + chromeHeight) * AspectRatio;
            var minimumWidth = Math.Min(preferredMinimumWidth, maximumWidth);
            var width = Clamp(rect.Width, minimumWidth, maximumWidth);
            var height = width / AspectRatio;
            var x = Clamp(rect.X, 0f, Math.Max(0f, safeScreenWidth - width));
            var y = Clamp(rect.Y, 0f, Math.Max(0f, safeScreenHeight - height));
            return new CameraWindowRect(x, y, width, height);
        }

        private static float Clamp(float value, float minimum, float maximum) =>
            Math.Max(minimum, Math.Min(maximum, value));
    }

    internal sealed class CameraWindowLayoutState
    {
        private readonly Dictionary<int, CameraWindowRect> _rects =
            new Dictionary<int, CameraWindowRect>();
        private readonly HashSet<int> _manual = new HashSet<int>();

        public CameraWindowRect Resolve(
            int cameraIndex,
            CameraWindowRect defaultRect,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            var source = _manual.Contains(cameraIndex)
                && _rects.TryGetValue(cameraIndex, out var stored)
                    ? stored
                    : defaultRect;
            var fitted = CameraWindowGeometry.FitToScreen(
                source,
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight);
            _rects[cameraIndex] = fitted;
            return fitted;
        }

        public void Store(
            int cameraIndex,
            CameraWindowRect rect,
            bool manuallyAdjusted)
        {
            _rects[cameraIndex] = rect;
            if (manuallyAdjusted)
                _manual.Add(cameraIndex);
        }

        public bool IsManual(int cameraIndex) => _manual.Contains(cameraIndex);

        public void Remove(int cameraIndex)
        {
            _rects.Remove(cameraIndex);
            _manual.Remove(cameraIndex);
        }

        public void Reset()
        {
            _rects.Clear();
            _manual.Clear();
        }
    }
}
```

The 16:9 constraint applies to the complete IMGUI window. `chromeHeight` is 27 pixels (24-pixel title plus 3-pixel bottom inset), so a minimum 100-pixel video content height produces a 127-pixel minimum window height. On screens too small for that minimum, fitting the screen takes precedence.

- [ ] **Step 5: Run tests and commit the pure geometry slice**

```powershell
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
git add CongyinReminderMod/CameraWindowGeometry.cs CongyinReminderMod.Tests/CameraWindowGeometryTests.cs CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj
git commit -m "feat: add testable camera window geometry"
```

Expected: geometry, independent state, reset, route, and native reaction tests all pass without loading Unity.

### Task 3: Add a pure actual-receive FPS tracker

**Files:**

- Create: `CongyinReminderMod/FrameRateTracker.cs`
- Create: `CongyinReminderMod.Tests/FrameRateTrackerTests.cs`
- Modify: `CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj`

- [ ] **Step 1: Link the new production file**

Add:

```xml
<Compile Include="..\CongyinReminderMod\FrameRateTracker.cs" Link="FrameRateTracker.cs" />
```

- [ ] **Step 2: Write failing FPS tests**

Create `FrameRateTrackerTests.cs`:

```csharp
using Xunit;

namespace CongyinReminderMod;

public sealed class FrameRateTrackerTests
{
    [Fact]
    public void TwentyFourArrivalsPerSecondReportTwentyFourFps()
    {
        var tracker = new FrameRateTracker(windowSeconds: 1.5);
        for (var index = 0; index <= 24; index++)
            tracker.Record(index / 24.0);

        Assert.Equal(24.0, tracker.GetFramesPerSecond(1.0), 1);
    }

    [Fact]
    public void StaleStreamNaturallyFallsToZero()
    {
        var tracker = new FrameRateTracker(windowSeconds: 1.5);
        tracker.Record(0.0);
        tracker.Record(0.5);

        Assert.Equal(2.0, tracker.GetFramesPerSecond(0.5), 1);
        Assert.Equal(0.0, tracker.GetFramesPerSecond(3.0), 1);
    }

    [Fact]
    public void CameraTrackersDoNotShareArrivalHistory()
    {
        var camera0 = new FrameRateTracker(windowSeconds: 1.5);
        var camera1 = new FrameRateTracker(windowSeconds: 1.5);
        camera0.Record(0.0);
        camera0.Record(0.25);
        camera1.Record(0.0);

        Assert.Equal(4.0, camera0.GetFramesPerSecond(0.25), 1);
        Assert.Equal(0.0, camera1.GetFramesPerSecond(0.25), 1);
    }

    [Fact]
    public void BackwardsClockResetsTheWindow()
    {
        var tracker = new FrameRateTracker(windowSeconds: 1.5);
        tracker.Record(10.0);
        tracker.Record(10.1);
        tracker.Record(1.0);

        Assert.Equal(0.0, tracker.GetFramesPerSecond(1.0), 1);
    }
}
```

- [ ] **Step 3: Run and observe the missing-type failure**

```powershell
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
```

- [ ] **Step 4: Implement the tracker**

Create `FrameRateTracker.cs`:

```csharp
using System;
using System.Collections.Generic;

namespace CongyinReminderMod
{
    internal sealed class FrameRateTracker
    {
        private readonly double _windowSeconds;
        private readonly Queue<double> _arrivals = new Queue<double>();
        private double _latest = double.NegativeInfinity;

        public FrameRateTracker(double windowSeconds = 1.5)
        {
            if (windowSeconds <= 0)
                throw new ArgumentOutOfRangeException(nameof(windowSeconds));
            _windowSeconds = windowSeconds;
        }

        public void Record(double now)
        {
            if (now < _latest)
                Reset();
            _arrivals.Enqueue(now);
            _latest = now;
            Prune(now);
        }

        public double GetFramesPerSecond(double now)
        {
            Prune(now);
            if (_arrivals.Count < 2)
                return 0.0;
            var elapsed = _latest - _arrivals.Peek();
            return elapsed > 0 ? (_arrivals.Count - 1) / elapsed : 0.0;
        }

        public void Reset()
        {
            _arrivals.Clear();
            _latest = double.NegativeInfinity;
        }

        private void Prune(double now)
        {
            while (_arrivals.Count > 1 && now - _arrivals.Peek() > _windowSeconds)
                _arrivals.Dequeue();
        }
    }
}
```

`UpdateFrame` will record only after `ImageConversion.LoadImage` succeeds, so the title represents valid JPEG frames actually processed by the Mod rather than the configured target.

- [ ] **Step 5: Run tests and commit**

```powershell
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
git add CongyinReminderMod/FrameRateTracker.cs CongyinReminderMod.Tests/FrameRateTrackerTests.cs CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj
git commit -m "feat: track per-camera received frame rate"
```

### Task 4: Integrate independent move, resize, reset, and FPS title into Unity

**Files:**

- Modify: `CongyinReminderMod/VideoCallOverlay.cs:1-173`
- Verify only: `CongyinReminderMod/Plugin.cs:43-84`
- Verify only: `CongyinReminderMod/ModSettings.cs:16-54`

- [ ] **Step 1: Replace ad-hoc window dictionaries with pure state**

In `VideoCallOverlay`, use these constants and fields:

```csharp
private const float Margin = 10f;
private const float HeaderHeight = 24f;
private const float BottomInset = 3f;
private const float ChromeHeight = HeaderHeight + BottomInset;
private const float MinContentHeight = 100f;
private const float ResizeHandleSize = 18f;
private readonly ManualLogSource _log;
private readonly ModSettings _settings;
private readonly Dictionary<int, Texture2D> _textures = new Dictionary<int, Texture2D>();
private readonly HashSet<int> _activeCameras = new HashSet<int>();
private readonly CameraWindowLayoutState _layout = new CameraWindowLayoutState();
private readonly Dictionary<int, FrameRateTracker> _frameRates =
    new Dictionary<int, FrameRateTracker>();
private int _resizingCamera = -1;
private int _resizeControlId = -1;
private Vector2 _resizeStartMouse;
private CameraWindowRect _resizeStartRect;
```

Remove `_windowRects` and `_manuallyMoved`. In `SetActiveCameras`, stale cleanup becomes:

```csharp
foreach (var cameraIndex in stale)
{
    UnityEngine.Object.Destroy(_textures[cameraIndex]);
    _textures.Remove(cameraIndex);
    _layout.Remove(cameraIndex);
    _frameRates.Remove(cameraIndex);
    if (_resizingCamera == cameraIndex)
        CancelResize();
}
```

- [ ] **Step 2: Record actual valid frame arrival**

Replace the `LoadImage` part of `UpdateFrame` with:

```csharp
try
{
    if (!ImageConversion.LoadImage(texture, frame.Jpeg, false))
    {
        _log.LogWarning("无法解码摄像头 #" + frame.CameraIndex + " 的 JPEG 帧");
        return;
    }
    if (!_frameRates.TryGetValue(frame.CameraIndex, out var tracker))
    {
        tracker = new FrameRateTracker();
        _frameRates[frame.CameraIndex] = tracker;
    }
    tracker.Record(Time.realtimeSinceStartup);
}
catch (Exception exception)
{
    _log.LogWarning("更新摄像头画面失败: " + exception.Message);
}
```

Keep the last valid texture after a damaged frame.

- [ ] **Step 3: Resolve automatic or manual rectangles without overwriting size**

Keep the existing camera sort/grid calculation, but calculate the default rectangle and resolve it as follows:

```csharp
var targetHeight = Mathf.Clamp(
    _settings.CameraHeight.Value,
    MinContentHeight + ChromeHeight,
    400f);
var targetWidth = targetHeight * CameraWindowGeometry.AspectRatio;
```

After the existing `defaultRect` calculation:

```csharp
var cameraIndex = cameraIndexes[position];
var resolved = _layout.Resolve(
    cameraIndex,
    FromUnity(defaultRect),
    Screen.width,
    Screen.height,
    MinContentHeight,
    ChromeHeight);
var rect = ToUnity(resolved);
var wasManual = _layout.IsManual(cameraIndex);
CameraWindowRect? resized = null;
var fps = _frameRates.TryGetValue(cameraIndex, out var tracker)
    ? tracker.GetFramesPerSecond(Time.realtimeSinceStartup)
    : 0.0;
var title = "● LIVE · CAMERA " + cameraIndex + " · " + fps.ToString("0.0") + " FPS";
var texture = _textures[cameraIndex];
var updated = GUI.Window(
    0x434700 + cameraIndex,
    rect,
    _ => resized = DrawCameraWindow(cameraIndex, texture, resolved),
    title);

var finalRect = resized ?? FromUnity(updated);
finalRect = CameraWindowGeometry.FitToScreen(
    finalRect,
    Screen.width,
    Screen.height,
    MinContentHeight,
    ChromeHeight);
var moved = Mathf.Abs(updated.x - rect.x) > 0.1f
    || Mathf.Abs(updated.y - rect.y) > 0.1f;
_layout.Store(cameraIndex, finalRect, wasManual || moved || resized.HasValue);
```

Add conversions:

```csharp
private static CameraWindowRect FromUnity(Rect rect) =>
    new CameraWindowRect(rect.x, rect.y, rect.width, rect.height);

private static Rect ToUnity(CameraWindowRect rect) =>
    new Rect(rect.X, rect.Y, rect.Width, rect.Height);
```

Delete the old unconditional assignments `rect.width = tileWidth` and `rect.height = tileHeight`; those lines are the current cause of manual size being lost every `OnGUI` call.

- [ ] **Step 4: Replace `DrawCameraWindow` with resize-aware IMGUI input**

Use:

```csharp
private CameraWindowRect? DrawCameraWindow(
    int cameraIndex,
    Texture2D texture,
    CameraWindowRect windowRect)
{
    var width = windowRect.Width;
    var height = windowRect.Height;
    var viewport = new Rect(
        3f,
        HeaderHeight,
        Math.Max(1f, width - 6f),
        Math.Max(1f, height - ChromeHeight));
    var textureAspect = texture.height > 0
        ? (float)texture.width / texture.height
        : CameraWindowGeometry.AspectRatio;
    var viewportAspect = viewport.width / Math.Max(1f, viewport.height);
    Rect fitted;
    if (textureAspect > viewportAspect)
    {
        var fittedHeight = viewport.width / textureAspect;
        fitted = new Rect(
            viewport.x,
            viewport.y + (viewport.height - fittedHeight) / 2f,
            viewport.width,
            fittedHeight);
    }
    else
    {
        var fittedWidth = viewport.height * textureAspect;
        fitted = new Rect(
            viewport.x + (viewport.width - fittedWidth) / 2f,
            viewport.y,
            fittedWidth,
            viewport.height);
    }

    var uv = _settings.MirrorCameraVideo.Value
        ? new Rect(1f, 0f, -1f, 1f)
        : new Rect(0f, 0f, 1f, 1f);
    GUI.DrawTextureWithTexCoords(fitted, texture, uv, true);

    var handle = new Rect(
        width - ResizeHandleSize,
        height - ResizeHandleSize,
        ResizeHandleSize,
        ResizeHandleSize);
    GUI.Box(handle, string.Empty);
    var current = Event.current;
    var controlId = GUIUtility.GetControlID(
        0x434800 + cameraIndex,
        FocusType.Passive,
        handle);
    var screenMouse = new Vector2(
        windowRect.X + current.mousePosition.x,
        windowRect.Y + current.mousePosition.y);

    if (current.type == EventType.MouseDown
        && current.button == 0
        && handle.Contains(current.mousePosition))
    {
        _resizingCamera = cameraIndex;
        _resizeControlId = controlId;
        _resizeStartMouse = screenMouse;
        _resizeStartRect = windowRect;
        GUIUtility.hotControl = controlId;
        current.Use();
        return null;
    }

    if (_resizingCamera == cameraIndex
        && GUIUtility.hotControl == _resizeControlId
        && current.type == EventType.MouseDrag)
    {
        var delta = screenMouse - _resizeStartMouse;
        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            _resizeStartRect,
            delta.x,
            delta.y,
            Screen.width,
            Screen.height,
            MinContentHeight,
            ChromeHeight);
        current.Use();
        return resized;
    }

    if (_resizingCamera == cameraIndex
        && GUIUtility.hotControl == _resizeControlId
        && current.type == EventType.MouseUp)
    {
        CancelResize();
        current.Use();
        return null;
    }

    if (_resizingCamera != cameraIndex)
        GUI.DragWindow(new Rect(0f, 0f, width, HeaderHeight));
    return null;
}
```

The handle has its own IMGUI hot control, so dragging beyond the current window edge continues to deliver resize events. Title dragging remains independent and needs no keyboard input.

Add a helper that releases only this overlay's own resize control:

```csharp
private void CancelResize()
{
    if (_resizeControlId >= 0 && GUIUtility.hotControl == _resizeControlId)
        GUIUtility.hotControl = 0;
    _resizeControlId = -1;
    _resizingCamera = -1;
}
```

- [ ] **Step 5: Reset and dispose all session-only state**

Replace `ResetLayout` state clearing with:

```csharp
public void ResetLayout()
{
    _layout.Reset();
    CancelResize();
    _log.LogInfo("已恢复视频窗口默认排列和大小");
}
```

In `Dispose`, after destroying textures:

```csharp
_textures.Clear();
_activeCameras.Clear();
_layout.Reset();
_frameRates.Clear();
CancelResize();
```

Do not persist position/size to `ModSettings`; confirmed scope is the current game session only. `Plugin.Update` already consumes only the latest frame per camera and already routes the optional F9 reset to `ResetLayout`, so no `Plugin.cs` change is required.

- [ ] **Step 6: Run pure tests and build against the installed Unity assemblies**

```powershell
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$gameRoot = 'D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story'
$managed = Join-Path $gameRoot 'Chill With You_Data\Managed'
$bepInEx = Join-Path $gameRoot 'BepInEx'
dotnet build CongyinReminderMod/CongyinReminderMod.csproj -c Release -p:BepInExDir="$bepInEx" -p:GameManagedDir="$managed"
```

Expected: all pure tests pass; Unity project builds with 0 errors. If this installed game uses a differently named `*_Data` directory, resolve it with the existing deployment script rather than guessing a path.

- [ ] **Step 7: Commit Unity integration**

```powershell
git add CongyinReminderMod/VideoCallOverlay.cs
git commit -m "feat: resize game camera windows and show received fps"
```

### Task 5: Wire latest-frame streaming into the detector loop

**Files:**

- Modify: `detector/main.py:37-145`
- Modify: `detector/main.py:231-315`

- [ ] **Step 1: Import and construct the bounded stream state**

Replace the video stream import with:

```python
from congyin_detector.video_stream import (
    LatestFrameBuffer,
    LatestFrameRateLimiter,
    encode_camera_frame,
)
```

Replace `last_streamed` with:

```python
stream_limiter = LatestFrameRateLimiter(config.video_stream.fps)
stream_buffer = LatestFrameBuffer()
stream_task: asyncio.Task[dict[int, str]] | None = None
last_encode_failure_logged: dict[int, float] = {}
```

After constructing `server` and before entering its context, define the detached stream worker:

```python
async def stream_batch(frames: dict[int, np.ndarray]) -> dict[int, str]:
    camera_indexes = list(frames)
    encoded = await asyncio.gather(
        *(
            asyncio.to_thread(
                encode_camera_frame,
                camera_index,
                frames[camera_index],
                config.video_stream,
            )
            for camera_index in camera_indexes
        ),
        return_exceptions=True,
    )
    failures: dict[int, str] = {}
    for camera_index, payload in zip(camera_indexes, encoded, strict=True):
        if isinstance(payload, BaseException):
            failures[camera_index] = str(payload)
            continue
        if payload is None:
            failures[camera_index] = "JPEG encoder returned no payload"
            continue
        await server.broadcast_binary(payload)
    return failures
```

The main loop creates this coroutine as a task and never awaits it while it is running. Encoding and WebSocket backpressure therefore cannot block inference result processing or the next 5 FPS inference scheduling decision.

- [ ] **Step 2: Forget timing when a camera is restarted or lost**

In the tray restart branch, after clearing that camera's cached frames:

```python
stream_limiter.forget(camera_index)
stream_buffer.discard(camera_index)
```

When `lost_indexes` is nonempty:

```python
for camera_index in lost_indexes:
    stream_limiter.forget(camera_index)
    stream_buffer.discard(camera_index)
```

- [ ] **Step 3: Harvest the detached task with rate-limited failure logging**

Near the start of each loop iteration, after camera restart tasks are harvested, add:

```python
if stream_task is not None and stream_task.done():
    try:
        failures = await stream_task
    except Exception:
        log.exception("摄像头视频流任务失败")
    else:
        failure_now = time.monotonic()
        for camera_index, reason in failures.items():
            last_logged = last_encode_failure_logged.get(
                camera_index, float("-inf")
            )
            if failure_now - last_logged < 30:
                continue
            log.warning(
                "摄像头 #%s 视频帧已丢弃: %s",
                camera_index,
                reason,
            )
            last_encode_failure_logged[camera_index] = failure_now
    stream_task = None
```

- [ ] **Step 4: Replace inline encoding with a one-slot mailbox and task launch**

Replace lines 294-314 with:

```python
if config.video_stream.enabled and server.has_clients:
    for camera_index, frame in new_frames.items():
        stream_buffer.put(camera_index, frame)
    if stream_task is None:
        selected = stream_buffer.take_ready(stream_limiter, now)
        if selected:
            stream_task = asyncio.create_task(stream_batch(selected))
else:
    stream_buffer.clear()
```

While a task encodes/sends, every new capture overwrites that camera's single pending buffer entry. When the task finishes, the next eligible task receives the current pending image. `CameraManager.snapshots()` and `Plugin._latestFrames` are also latest-only by camera index, so no stage contains an unbounded historical frame queue.

- [ ] **Step 5: Cancel the video task during shutdown**

At the beginning of `finally`, before closing cameras/server resources, add:

```python
if stream_task is not None:
    stream_task.cancel()
    with suppress(asyncio.CancelledError, Exception):
        await stream_task
```

- [ ] **Step 6: Run the detector regression suite**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest detector.tests.test_video_stream -v
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
git diff --check
```

Expected: all tests pass; the independent `InferenceScheduler(config.model.target_fps)` remains exactly 5 FPS; no inline `await asyncio.gather(*stream_jobs)` remains in the main loop.

- [ ] **Step 7: Commit runtime integration**

```powershell
git add detector/main.py
git commit -m "feat: stream only current camera frames"
```

### Task 6: Document, verify, deploy, relaunch, and accept the game UI

**Files:**

- Modify: `README.md:71-133`
- Verify: all files from Tasks 1-5
- Deploy to: `D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story\BepInEx\plugins\CongyinReminder`
- Read: `detector/logs/detector.log`
- Read: `D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story\BepInEx\LogOutput.log`

- [ ] **Step 1: Update operating documentation**

Make these exact content changes:

- change the `video_stream.fps` table default from 5 to 24;
- state that capture remains 30 FPS and model inference remains 5 FPS;
- replace “default 640px, 5fps” with “maximum width 640px, JPEG quality 72, target 24fps per camera”;
- document title-bar drag, visible bottom-right resize handle, fixed 16:9 shape, 100px minimum content height, screen clamping, and per-camera session-only state;
- document title text such as `● LIVE · CAMERA 0 · 23.7 FPS` as measured valid receive rate;
- state that layout reset clears both position and size overrides;
- state that lowering `video_stream.fps` to 15 or 5 is the rollback if dual-stream CPU or bandwidth cost is excessive;
- explicitly say these interactions occur in the game overlay and do not create or require a desktop camera preview.

- [ ] **Step 2: Run the complete automated verification**

```powershell
$env:PYTHONPATH = "detector"
& .\detector\.venv\Scripts\python.exe -m unittest discover -s detector/tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$gameRoot = 'D:\Program Files (x86)\Steam\steamapps\common\Chill with You Lo-Fi Story'
& .\scripts\build_and_deploy_mod.ps1 -GameRoot $gameRoot
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --check
```

Expected: Python and C# tests pass; Unity build has 0 errors; deployment prints the recoverable backup directory; whitespace check prints nothing.

- [ ] **Step 3: Commit documentation before launching runtime artifacts**

```powershell
git add README.md
git commit -m "docs: describe interactive 24 fps game cameras"
```

- [ ] **Step 4: Restart only the scoped detector and game processes**

Resolve candidate process executable paths read-only before stopping anything. Stop only detector processes launched from `G:\lofi_mod\detector` and the game executable under the explicit game root. Do not stop unrelated Python, PowerShell, Steam, camera, keyboard, or Windows processes.

Start the detector from `scripts/run_detector.ps1` with formal `detector/config.yaml`. Start the game executable from the game root. Confirm `BepInEx/LogOutput.log` shows Congyin Reminder loaded and WebSocket connected. Runtime logs, generated config, DLLs, and backups remain untracked.

- [ ] **Step 5: Perform independent window interaction acceptance**

With Camera 0 and Camera 1 visible in the game:

1. Drag Camera 0 by its title bar; Camera 1 must not move.
2. Drag Camera 1 by its title bar; Camera 0 must not move.
3. Drag Camera 0's bottom-right handle larger and smaller; its rectangle remains 16:9, video content remains visible, and Camera 1 size is unchanged.
4. Repeat for Camera 1.
5. Drag/resize toward every screen edge; the complete window remains on screen and content height does not go below 100px when the screen can accommodate it.
6. Invoke the existing layout reset (F9 only when debug hotkeys are temporarily enabled); both location and size return to automatic defaults. Restore debug hotkeys to disabled afterward.

- [ ] **Step 6: Perform stream/FPS/latency acceptance**

1. Confirm each title displays its own measured FPS and values change independently if one camera is covered or restarted.
2. With two stable cameras, observe a rate close to 24 FPS; small hardware/JPEG variation is acceptable, but the title must not show a hard-coded 24.0.
3. Confirm detector diagnostics still report model inference near 5 FPS, not 24 FPS.
4. Restart one camera and confirm the other continues without position, size, or FPS history being overwritten.
5. Leave both streams running for 30 minutes. Visual latency must not grow over time; temporary encoding slowdown may reduce FPS but must recover using current frames.
6. During the same 30 minutes, type with the external keyboard in a normal Windows application. It must remain usable without replugging. This feature must add no key hooks or keyboard polling.

- [ ] **Step 7: Capture final evidence and rollback information**

Record automated test counts, Mod build result, deployment backup path, measured Camera 0/1 FPS range, 5 FPS inference observation, window tests, 30-minute latency result, and external keyboard result. If the target cannot remain near 24 FPS, preserve all interaction changes and lower only `video_stream.fps`; do not increase YOLO inference frequency.

---

## Completion gate

This plan is complete only when:

- Python tests prove a 24 FPS/30-max configuration and per-camera no-catch-up limiter;
- C# tests prove 16:9 resize, 100px content minimum, screen fitting, independent Camera 0/1 state, reset, and per-camera measured FPS;
- the installed Mod builds, deploys, loads, and receives valid JPEG frames;
- both game windows move and resize independently using only the mouse;
- title FPS is measured rather than fixed, stream latency does not accumulate, and inference remains 5 FPS;
- the external keyboard remains usable during the combined 30-minute run.
