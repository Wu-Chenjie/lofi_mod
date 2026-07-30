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

    [Theory]
    [InlineData(160f, 90f, 480f)]
    [InlineData(-160f, -90f, 160f)]
    [InlineData(160f, -90f, 480f)]
    [InlineData(-160f, 90f, 160f)]
    public void HorizontalDeltaWinsExactDominantMagnitudeTies(
        float deltaX,
        float deltaY,
        float expectedWidth)
    {
        var start = new CameraWindowRect(100f, 80f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, deltaX, deltaY, 1920f, 1080f, 0f, 0f);

        Assert.Equal(expectedWidth, resized.Width, 3);
        Assert.Equal(100f, resized.X);
        Assert.Equal(80f, resized.Y);
    }

    [Theory]
    [InlineData(160.1f, -90f, 480.1f)]
    [InlineData(159.9f, -90f, 160f)]
    public void DominantAxisChangesOnlyAfterCrossingTheTie(
        float deltaX,
        float deltaY,
        float expectedWidth)
    {
        var start = new CameraWindowRect(100f, 80f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, deltaX, deltaY, 1920f, 1080f, 0f, 0f);

        Assert.Equal(expectedWidth, resized.Width, 3);
    }

    [Fact]
    public void BottomRightResizeLimitsSizeWithoutMovingAValidStartAnchor()
    {
        var start = new CameraWindowRect(500f, 300f, 200f, 112.5f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, 200f, 0f, 800f, 600f, 100f, ChromeHeight);

        Assert.Equal(500f, resized.X);
        Assert.Equal(300f, resized.Y);
        Assert.Equal(300f, resized.Width, 3);
        Assert.Equal(168.75f, resized.Height, 3);
        Assert.True(resized.Right <= 800f);
        Assert.True(resized.Bottom <= 600f);
    }

    [Fact]
    public void BottomRightResizeKeepsOnScreenAnchorWhenMinimumCannotFitThere()
    {
        var start = new CameraWindowRect(700f, 500f, 80f, 45f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, 50f, 0f, 800f, 600f, 100f, ChromeHeight);

        Assert.Equal(700f, resized.X);
        Assert.Equal(500f, resized.Y);
        Assert.Equal(100f, resized.Width, 3);
        Assert.Equal(56.25f, resized.Height, 3);
        Assert.Equal(800f, resized.Right, 3);
        Assert.True(resized.Bottom <= 600f);
    }

    [Fact]
    public void BottomRightResizeKeepsOnScreenAnchorWhenStartingSizeOverflows()
    {
        var start = new CameraWindowRect(700f, 500f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, 200f, 0f, 800f, 600f, 100f, ChromeHeight);

        Assert.Equal(700f, resized.X);
        Assert.Equal(500f, resized.Y);
        Assert.Equal(100f, resized.Width, 3);
        Assert.Equal(56.25f, resized.Height, 3);
        Assert.Equal(800f, resized.Right, 3);
        Assert.True(resized.Bottom <= 600f);
    }

    [Fact]
    public void BottomRightResizeNormalizesAnOutOfBoundsStartBeforeDragging()
    {
        var start = new CameraWindowRect(900f, 700f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start, 100f, 0f, 800f, 600f, 100f, ChromeHeight);

        Assert.Equal(480f, resized.X, 3);
        Assert.Equal(420f, resized.Y, 3);
        Assert.Equal(320f, resized.Width, 3);
        Assert.Equal(180f, resized.Height, 3);
        Assert.True(resized.X >= 0f);
        Assert.True(resized.Y >= 0f);
        Assert.True(resized.Right <= 800f);
        Assert.True(resized.Bottom <= 600f);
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
    public void NonPositiveScreenUsesOneByOneFallbackWithoutChangingManualIntent()
    {
        var state = new CameraWindowLayoutState();
        var defaultRect = new CameraWindowRect(10f, 10f, 320f, 180f);
        var adjusted = new CameraWindowRect(50f, 60f, 480f, 270f);
        state.Store(0, adjusted, manuallyAdjusted: true);

        var fallback = state.Resolve(
            0, defaultRect, 0f, -100f, 100f, ChromeHeight);
        var restored = state.Resolve(
            0, defaultRect, 1920f, 1080f, 100f, ChromeHeight);

        Assert.Equal(1f, fallback.Width, 3);
        Assert.Equal(1f / CameraWindowGeometry.AspectRatio, fallback.Height, 3);
        Assert.Equal(adjusted.X, restored.X);
        Assert.Equal(adjusted.Y, restored.Y);
        Assert.Equal(adjusted.Width, restored.Width);
        Assert.Equal(adjusted.Height, restored.Height);
        Assert.True(state.IsManual(0));
    }

    [Theory]
    [InlineData(float.NaN, 0f, 320f, 180f)]
    [InlineData(0f, float.NegativeInfinity, 320f, 180f)]
    [InlineData(0f, 0f, float.PositiveInfinity, 180f)]
    [InlineData(0f, 0f, 320f, float.NaN)]
    [InlineData(0f, 0f, 0f, 180f)]
    [InlineData(0f, 0f, 320f, -1f)]
    public void FitToScreenRejectsInvalidRectangles(
        float x,
        float y,
        float width,
        float height)
    {
        var invalid = new CameraWindowRect(x, y, width, height);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CameraWindowGeometry.FitToScreen(
                invalid, 1920f, 1080f, 100f, ChromeHeight));
    }

    [Theory]
    [InlineData(float.NaN, 0f)]
    [InlineData(float.PositiveInfinity, 0f)]
    [InlineData(0f, float.NaN)]
    [InlineData(0f, float.NegativeInfinity)]
    public void ResizeRejectsNonFiniteDragDeltas(float deltaX, float deltaY)
    {
        var start = new CameraWindowRect(100f, 80f, 320f, 180f);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CameraWindowGeometry.ResizeFromBottomRight(
                start,
                deltaX,
                deltaY,
                1920f,
                1080f,
                100f,
                ChromeHeight));
    }

    [Theory]
    [InlineData(float.NaN, 1080f, 100f, ChromeHeight)]
    [InlineData(float.PositiveInfinity, 1080f, 100f, ChromeHeight)]
    [InlineData(1920f, float.NegativeInfinity, 100f, ChromeHeight)]
    [InlineData(1920f, 1080f, float.NaN, ChromeHeight)]
    [InlineData(1920f, 1080f, float.PositiveInfinity, ChromeHeight)]
    [InlineData(1920f, 1080f, -1f, ChromeHeight)]
    [InlineData(1920f, 1080f, 100f, float.NaN)]
    [InlineData(1920f, 1080f, 100f, float.NegativeInfinity)]
    [InlineData(1920f, 1080f, 100f, -1f)]
    public void FitToScreenRejectsInvalidScreenOrMinimumArguments(
        float screenWidth,
        float screenHeight,
        float minContentHeight,
        float chromeHeight)
    {
        var rect = new CameraWindowRect(100f, 80f, 320f, 180f);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CameraWindowGeometry.FitToScreen(
                rect,
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight));
    }

    [Fact]
    public void ExtremeFiniteInputsStillReturnFiniteGeometry()
    {
        var start = new CameraWindowRect(100f, 80f, 320f, 180f);

        var resized = CameraWindowGeometry.ResizeFromBottomRight(
            start,
            float.MaxValue,
            -float.MaxValue,
            float.MaxValue,
            float.MaxValue,
            float.MaxValue,
            float.MaxValue);

        Assert.True(float.IsFinite(resized.X));
        Assert.True(float.IsFinite(resized.Y));
        Assert.True(float.IsFinite(resized.Width));
        Assert.True(float.IsFinite(resized.Height));
        Assert.True(float.IsFinite(resized.Right));
        Assert.True(float.IsFinite(resized.Bottom));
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
    public void ResolveRestoresManualIntentAfterScreenShrinksAndExpands()
    {
        var state = new CameraWindowLayoutState();
        var defaultRect = new CameraWindowRect(10f, 10f, 320f, 180f);
        var adjusted = new CameraWindowRect(50f, 60f, 480f, 270f);
        state.Store(0, adjusted, manuallyAdjusted: true);

        var shrunk = state.Resolve(
            0, defaultRect, 400f, 200f, 100f, ChromeHeight);
        var restored = state.Resolve(
            0, defaultRect, 1920f, 1080f, 100f, ChromeHeight);

        Assert.True(shrunk.Width < adjusted.Width);
        Assert.Equal(adjusted.X, restored.X);
        Assert.Equal(adjusted.Y, restored.Y);
        Assert.Equal(adjusted.Width, restored.Width);
        Assert.Equal(adjusted.Height, restored.Height);
        Assert.True(state.IsManual(0));
    }

    [Fact]
    public void StoreWithFalseClearsManualOverrideAndUsesCurrentDefault()
    {
        var state = new CameraWindowLayoutState();
        var defaultRect = new CameraWindowRect(10f, 20f, 320f, 180f);
        var adjusted = new CameraWindowRect(30f, 40f, 480f, 270f);
        var automaticSnapshot = new CameraWindowRect(700f, 500f, 480f, 270f);

        state.Store(0, adjusted, manuallyAdjusted: true);
        state.Store(0, automaticSnapshot, manuallyAdjusted: false);

        var resolved = state.Resolve(
            0, defaultRect, 1920f, 1080f, 100f, ChromeHeight);
        Assert.False(state.IsManual(0));
        Assert.Equal(defaultRect.X, resolved.X);
        Assert.Equal(defaultRect.Width, resolved.Width);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void StoreRejectsInvalidRectWithoutChangingManualIntent(
        bool manuallyAdjusted)
    {
        var state = new CameraWindowLayoutState();
        var defaultRect = new CameraWindowRect(10f, 20f, 320f, 180f);
        var adjusted = new CameraWindowRect(30f, 40f, 480f, 270f);
        var invalid = new CameraWindowRect(float.NaN, 50f, 640f, 360f);
        state.Store(0, adjusted, manuallyAdjusted: true);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            state.Store(0, invalid, manuallyAdjusted));

        var resolved = state.Resolve(
            0, defaultRect, 1920f, 1080f, 100f, ChromeHeight);
        Assert.True(state.IsManual(0));
        Assert.Equal(adjusted.X, resolved.X);
        Assert.Equal(adjusted.Y, resolved.Y);
        Assert.Equal(adjusted.Width, resolved.Width);
        Assert.Equal(adjusted.Height, resolved.Height);
    }

    [Fact]
    public void ResolveRejectsInvalidDefaultWithoutChangingManualIntent()
    {
        var state = new CameraWindowLayoutState();
        var adjusted = new CameraWindowRect(30f, 40f, 480f, 270f);
        var invalidDefault = new CameraWindowRect(
            10f,
            20f,
            float.PositiveInfinity,
            180f);
        var validDefault = new CameraWindowRect(10f, 20f, 320f, 180f);
        state.Store(0, adjusted, manuallyAdjusted: true);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            state.Resolve(
                0,
                invalidDefault,
                1920f,
                1080f,
                100f,
                ChromeHeight));

        var resolved = state.Resolve(
            0, validDefault, 1920f, 1080f, 100f, ChromeHeight);
        Assert.True(state.IsManual(0));
        Assert.Equal(adjusted.X, resolved.X);
        Assert.Equal(adjusted.Y, resolved.Y);
        Assert.Equal(adjusted.Width, resolved.Width);
        Assert.Equal(adjusted.Height, resolved.Height);
    }
}
