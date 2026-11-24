using System.Reflection;
using BepInEx.Logging;
using UnityEngine;
using Xunit;

namespace CongyinReminderMod;

[Collection("VideoCallOverlay Unity fakes")]
public sealed class VideoCallOverlayLifecycleTests
{
    private static readonly CameraWindowRect DefaultRect =
        new(10f, 10f, 320f, 180f);
    private static readonly CameraWindowRect AdjustedRect =
        new(50f, 60f, 480f, 270f);

    public VideoCallOverlayLifecycleTests()
    {
        UnityEngine.Object.Reset();
        ImageConversion.Reset();
        Application.Reset();
        Time.realtimeSinceStartupAsDouble = 1.0;
    }

    [Fact]
    public void TemporaryTopologyRemovalDestroysTextureButPreservesManualLayout()
    {
        var overlay = CreateOverlay();
        try
        {
            overlay.UpdateFrame(Frame(0));
            var texture = Assert.Single(Textures(overlay)).Value;
            Layout(overlay).Store(0, AdjustedRect, manuallyAdjusted: true);
            overlay.SetActiveCameras(new[] { 0 });

            overlay.SetActiveCameras(Array.Empty<int>());

            Assert.Contains(texture, UnityEngine.Object.Destroyed);
            Assert.Empty(Textures(overlay));

            overlay.SetActiveCameras(new[] { 0 });
            overlay.UpdateFrame(Frame(0));

            Assert.True(Layout(overlay).IsManual(0));
            Assert.Equal(AdjustedRect, ResolveLayout(overlay, 0));
        }
        finally
        {
            overlay.Dispose();
        }
    }

    [Fact]
    public void RemovedCameraFrameIsRejectedUntilAuthoritativeReconnect()
    {
        var overlay = CreateOverlay();
        try
        {
            overlay.SetActiveCameras(new[] { 0 });
            overlay.UpdateFrame(Frame(0));
            overlay.SetActiveCameras(Array.Empty<int>());
            var loadCallsAfterRemoval = ImageConversion.LoadCalls;

            overlay.UpdateFrame(Frame(0));

            Assert.Equal(loadCallsAfterRemoval, ImageConversion.LoadCalls);
            Assert.Empty(Textures(overlay));

            overlay.SetActiveCameras(new[] { 0 });
            overlay.UpdateFrame(Frame(0));

            Assert.Equal(loadCallsAfterRemoval + 1, ImageConversion.LoadCalls);
            Assert.Single(Textures(overlay));
        }
        finally
        {
            overlay.Dispose();
        }
    }

    [Fact]
    public void DisposeDestroysTextureAndClearsSessionLayout()
    {
        var overlay = CreateOverlay();
        var layout = Layout(overlay);
        layout.Store(0, AdjustedRect, manuallyAdjusted: true);
        overlay.SetActiveCameras(new[] { 0 });
        overlay.UpdateFrame(Frame(0));
        var texture = Assert.Single(Textures(overlay)).Value;

        overlay.Dispose();

        Assert.Contains(texture, UnityEngine.Object.Destroyed);
        Assert.False(layout.IsManual(0));
        Assert.Empty(Textures(overlay));
    }

    [Fact]
    public void ExplicitResetClearsLayoutWithoutDestroyingActiveTexture()
    {
        var overlay = CreateOverlay();
        try
        {
            overlay.UpdateFrame(Frame(0));
            var texture = Assert.Single(Textures(overlay)).Value;
            Layout(overlay).Store(0, AdjustedRect, manuallyAdjusted: true);

            overlay.ResetLayout();

            Assert.False(Layout(overlay).IsManual(0));
            Assert.Same(texture, Assert.Single(Textures(overlay)).Value);
            Assert.DoesNotContain(texture, UnityEngine.Object.Destroyed);
        }
        finally
        {
            overlay.Dispose();
        }
    }

    private static VideoCallOverlay CreateOverlay() =>
        new(new ManualLogSource(), new ModSettings());

    private static CameraFrame Frame(int cameraIndex) =>
        new(cameraIndex, 0L, new byte[] { 1, 2, 3 });

    private static CameraWindowLayoutState Layout(VideoCallOverlay overlay) =>
        GetField<CameraWindowLayoutState>(overlay, "_layout");

    private static Dictionary<int, Texture2D> Textures(
        VideoCallOverlay overlay) =>
        GetField<Dictionary<int, Texture2D>>(overlay, "_textures");

    private static T GetField<T>(VideoCallOverlay overlay, string name) =>
        (T)(typeof(VideoCallOverlay)
            .GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!
            .GetValue(overlay)!);

    private static CameraWindowRect ResolveLayout(
        VideoCallOverlay overlay,
        int cameraIndex) =>
        Layout(overlay).Resolve(
            cameraIndex,
            DefaultRect,
            1920f,
            1080f,
            100f,
            27f);
}

[CollectionDefinition("VideoCallOverlay Unity fakes", DisableParallelization = true)]
public sealed class VideoCallOverlayUnityFakeCollection;

internal sealed class TestConfigEntry<T>(T value)
{
    public T Value { get; set; } = value;
}

internal sealed class ModSettings
{
    public TestConfigEntry<bool> ShowCameraVideo { get; } = new(true);
    public TestConfigEntry<float> CameraHeight { get; } = new(200f);
    public TestConfigEntry<bool> MirrorCameraVideo { get; } = new(true);
}

internal sealed class CameraFrame(int cameraIndex, long timestampMs, byte[] jpeg)
{
    public int CameraIndex { get; } = cameraIndex;
    public long TimestampMs { get; } = timestampMs;
    public byte[] Jpeg { get; } = jpeg;
}
