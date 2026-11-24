using Xunit;

namespace CongyinReminderMod;

public sealed class CameraFrameTests
{
    [Fact]
    public void CopiesOnlyCurrentMessageBeforeReceiveBufferIsReused()
    {
        byte[] buffer = { 67, 71, 82, 70, 1, 2, 1, 4, 3, 2, 1, 0, 0, 0, 0, 7, 8, 99 };
        var frame = CameraFrame.Parse(buffer.AsSpan(0, 17));
        Array.Clear(buffer);

        Assert.NotNull(frame);
        Assert.Equal(258, frame.CameraIndex);
        Assert.Equal(0x01020304L, frame.TimestampMs);
        Assert.Equal(new byte[] { 7, 8 }, frame.Jpeg);
    }

    [Fact]
    public void RejectsShortMessagesAndUnsupportedVersions()
    {
        byte[] buffer = { 67, 71, 82, 70, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7 };
        Assert.Null(CameraFrame.Parse(buffer.AsSpan(0, 15)));
        buffer[4] = 2;
        Assert.Null(CameraFrame.Parse(buffer));
    }
}
