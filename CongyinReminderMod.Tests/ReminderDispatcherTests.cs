using System;
using System.Collections.Generic;
using Xunit;

namespace CongyinReminderMod
{
    public sealed class ReminderDispatcherTests
    {
        private enum FakeReactionType
        {
            Click = 0,
            HeroineSelf = 1
        }

        private sealed class ThrowingFacility
        {
            public bool ReactionReady(FakeReactionType reaction) =>
                throw new InvalidOperationException("scene is busy");
        }

        [Fact]
        public void PhoneNativeSuccessSuppressesAllLegacyFeedback()
        {
            var calls = new List<string>();

            Dispatch("phone", nativeResult: true, voiceResult: false, calls);

            Assert.Equal(new[] { "native" }, calls);
        }

        [Fact]
        public void PhoneNativeFailureFallsBackInAnimationVoiceAudioOrder()
        {
            var calls = new List<string>();

            Dispatch("phone", nativeResult: false, voiceResult: false, calls);

            Assert.Equal(new[] { "native", "animation", "voice", "audio" }, calls);
        }

        [Fact]
        public void NativeInvocationExceptionFallsBackInAnimationVoiceAudioOrder()
        {
            var calls = new List<string>();
            var target = new ThrowingFacility();
            var error = string.Empty;

            ReminderDispatcher.Dispatch(
                "phone",
                () =>
                {
                    calls.Add("native");
                    return NativeReactionInvoker.Resolve(target.GetType(), out _)!.TryInvoke(target, out error);
                },
                () => calls.Add("animation"),
                () =>
                {
                    calls.Add("voice");
                    return false;
                },
                () => calls.Add("audio"));

            Assert.Equal(new[] { "native", "animation", "voice", "audio" }, calls);
            Assert.Contains("scene is busy", error);
        }

        [Fact]
        public void NativeCallbackExceptionFallsBackInAnimationVoiceAudioOrder()
        {
            var calls = new List<string>();

            ReminderDispatcher.Dispatch(
                "phone",
                () =>
                {
                    calls.Add("native");
                    throw new InvalidOperationException("metadata unavailable");
                },
                () => calls.Add("animation"),
                () =>
                {
                    calls.Add("voice");
                    return false;
                },
                () => calls.Add("audio"));

            Assert.Equal(new[] { "native", "animation", "voice", "audio" }, calls);
        }

        [Fact]
        public void SuccessfulVoiceSuppressesAdditionalAudio()
        {
            var calls = new List<string>();

            Dispatch("phone", nativeResult: false, voiceResult: true, calls);

            Assert.Equal(new[] { "native", "animation", "voice" }, calls);
        }

        [Theory]
        [InlineData("away")]
        [InlineData("sit_too_long")]
        public void NonSlackingBehaviorNeverAttemptsNativeClick(string behavior)
        {
            var calls = new List<string>();

            Dispatch(behavior, nativeResult: true, voiceResult: false, calls);

            Assert.Equal(new[] { "animation", "voice", "audio" }, calls);
        }

        private static void Dispatch(
            string behavior,
            bool nativeResult,
            bool voiceResult,
            List<string> calls)
        {
            ReminderDispatcher.Dispatch(
                behavior,
                () =>
                {
                    calls.Add("native");
                    return nativeResult;
                },
                () => calls.Add("animation"),
                () =>
                {
                    calls.Add("voice");
                    return voiceResult;
                },
                () => calls.Add("audio"));
        }
    }
}
