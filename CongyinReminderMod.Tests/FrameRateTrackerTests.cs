using Xunit;

namespace CongyinReminderMod;

public sealed class FrameRateTrackerTests
{
    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void WindowMustBeFiniteAndPositive(double windowSeconds)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new FrameRateTracker(windowSeconds));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void RecordRejectsNonFiniteTimeWithoutChangingHistory(double now)
    {
        var tracker = new FrameRateTracker();
        tracker.Record(0.0);
        tracker.Record(0.5);

        Assert.Throws<ArgumentOutOfRangeException>(() => tracker.Record(now));
        Assert.Equal(2.0, tracker.GetFramesPerSecond(0.5), 1);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void QueryRejectsNonFiniteTimeWithoutChangingHistory(double now)
    {
        var tracker = new FrameRateTracker();
        tracker.Record(0.0);
        tracker.Record(0.5);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            tracker.GetFramesPerSecond(now));
        Assert.Equal(2.0, tracker.GetFramesPerSecond(0.5), 1);
    }

    [Fact]
    public void BackwardsQueryClockResetsTheWindow()
    {
        var tracker = new FrameRateTracker();
        tracker.Record(10.0);
        tracker.Record(10.5);

        Assert.Equal(0.0, tracker.GetFramesPerSecond(1.0));
        Assert.Equal(0.0, tracker.GetFramesPerSecond(10.5));
    }

    [Fact]
    public void SingleArrivalReportsZero()
    {
        var tracker = new FrameRateTracker();
        tracker.Record(4.0);

        Assert.Equal(0.0, tracker.GetFramesPerSecond(4.0));
    }

    [Fact]
    public void ResetClearsHistoryAndAllowsAnEarlierTimeline()
    {
        var tracker = new FrameRateTracker();
        tracker.Record(10.0);
        tracker.Record(10.5);

        tracker.Reset();
        Assert.Equal(0.0, tracker.GetFramesPerSecond(10.5));

        tracker.Record(1.0);

        Assert.Equal(0.0, tracker.GetFramesPerSecond(1.0));
    }

    [Fact]
    public void ResetClearsOldHistoryBeforeTrackingANewTimeline()
    {
        var tracker = new FrameRateTracker();
        tracker.Record(10.0);
        tracker.Record(10.5);

        tracker.Reset();
        tracker.Record(1.0);
        tracker.Record(1.5);

        Assert.Equal(2.0, tracker.GetFramesPerSecond(1.5), 1);
    }

    [Fact]
    public void DefaultWindowKeepsExactBoundaryAndExpiresImmediatelyAfter()
    {
        var tracker = new FrameRateTracker();
        tracker.Record(0.0);
        tracker.Record(1.5);

        Assert.Equal(2.0 / 3.0, tracker.GetFramesPerSecond(1.5), 12);
        Assert.Equal(
            0.0,
            tracker.GetFramesPerSecond(double.BitIncrement(1.5)));
    }

    [Fact]
    public void ExtremeFiniteTimingNeverReportsInfiniteOrNegativeFps()
    {
        var tracker = new FrameRateTracker(double.Epsilon);
        tracker.Record(0.0);
        tracker.Record(double.Epsilon);

        var fps = tracker.GetFramesPerSecond(double.Epsilon);

        Assert.True(double.IsFinite(fps));
        Assert.True(fps >= 0.0);
    }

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

    [Fact]
    public void BackwardsRecordClearsOldHistoryBeforeTrackingANewTimeline()
    {
        var tracker = new FrameRateTracker(windowSeconds: 1.5);
        tracker.Record(10.0);
        tracker.Record(10.5);

        tracker.Record(1.0);
        tracker.Record(1.5);

        Assert.Equal(2.0, tracker.GetFramesPerSecond(1.5), 1);
    }
}
