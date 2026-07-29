using Xunit;

namespace CongyinReminderMod
{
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
}
