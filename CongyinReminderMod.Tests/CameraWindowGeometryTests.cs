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
    public void BottomRightDragUsesVerticalDeltaWhenItIsDominant()
    {
        var start = new CameraWindowRect(100f, 80f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, 20f, 90f, 1920f, 1080f, 100f, ChromeHeight);

        Assert.Equal(480f, resized.Width, 3);
        Assert.Equal(270f, resized.Height, 3);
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
    public void ExtremelySmallScreenTakesPriorityOverPreferredMinimum()
    {
        var start = new CameraWindowRect(700f, 500f, 480f, 270f);

        var fitted = CameraWindowGeometry.FitToScreen(
            start, 120f, 60f, 100f, ChromeHeight);

        Assert.Equal(60f * 16f / 9f, fitted.Width, 3);
        Assert.Equal(60f, fitted.Height, 3);
        Assert.Equal(0f, fitted.Y);
        Assert.True(fitted.X >= 0f);
        Assert.True(fitted.Right <= 120.001f);
        Assert.True(fitted.Bottom <= 60.001f);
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

    [Fact]
    public void RemoveClearsOnlyTheSelectedCameraOverride()
    {
        var state = new CameraWindowLayoutState();
        var default0 = new CameraWindowRect(10f, 20f, 320f, 180f);
        var default1 = new CameraWindowRect(350f, 20f, 320f, 180f);
        var adjusted0 = new CameraWindowRect(30f, 40f, 480f, 270f);
        var adjusted1 = new CameraWindowRect(400f, 50f, 480f, 270f);
        state.Store(0, adjusted0, manuallyAdjusted: true);
        state.Store(1, adjusted1, manuallyAdjusted: true);

        state.Remove(0);

        var camera0 = state.Resolve(0, default0, 1920f, 1080f, 100f, ChromeHeight);
        var camera1 = state.Resolve(1, default1, 1920f, 1080f, 100f, ChromeHeight);
        Assert.Equal(default0.X, camera0.X);
        Assert.Equal(default0.Width, camera0.Width);
        Assert.False(state.IsManual(0));
        Assert.Equal(adjusted1.X, camera1.X);
        Assert.Equal(adjusted1.Width, camera1.Width);
        Assert.True(state.IsManual(1));
    }

    [Fact]
    public void ResolveRefitsManualOverrideWhenScreenBecomesSmaller()
    {
        var state = new CameraWindowLayoutState();
        var defaultRect = new CameraWindowRect(10f, 10f, 320f, 180f);
        var adjusted = new CameraWindowRect(50f, 60f, 480f, 270f);
        state.Store(0, adjusted, manuallyAdjusted: true);

        var resolved = state.Resolve(
            0, defaultRect, 400f, 200f, 100f, ChromeHeight);

        Assert.True(resolved.X >= 0f);
        Assert.True(resolved.Y >= 0f);
        Assert.True(resolved.Right <= 400.001f);
        Assert.True(resolved.Bottom <= 200.001f);
        Assert.Equal(16f / 9f, resolved.Width / resolved.Height, 3);
        Assert.True(state.IsManual(0));
    }

    [Fact]
    public void StorePreservesManualStatusAndAutomaticEntriesUseCurrentDefault()
    {
        var state = new CameraWindowLayoutState();
        var default0 = new CameraWindowRect(10f, 20f, 320f, 180f);
        var default1 = new CameraWindowRect(350f, 20f, 320f, 180f);
        var adjusted0 = new CameraWindowRect(30f, 40f, 480f, 270f);
        var updated0 = new CameraWindowRect(50f, 60f, 640f, 360f);
        var automaticSnapshot = new CameraWindowRect(700f, 500f, 480f, 270f);

        state.Store(0, adjusted0, manuallyAdjusted: true);
        state.Store(0, updated0, manuallyAdjusted: false);
        state.Store(1, automaticSnapshot, manuallyAdjusted: false);

        var camera0 = state.Resolve(0, default0, 1920f, 1080f, 100f, ChromeHeight);
        var camera1 = state.Resolve(1, default1, 1920f, 1080f, 100f, ChromeHeight);
        Assert.True(state.IsManual(0));
        Assert.Equal(updated0.X, camera0.X);
        Assert.Equal(updated0.Width, camera0.Width);
        Assert.False(state.IsManual(1));
        Assert.Equal(default1.X, camera1.X);
        Assert.Equal(default1.Width, camera1.Width);
    }
}
