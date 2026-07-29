using System;
using Xunit;

namespace CongyinReminderMod
{
    public sealed class NativeReactionInvokerTests
    {
        private enum FakeReactionType
        {
            Normal = 0,
            Special = 1
        }

        private sealed class FakeFacility
        {
            public bool Result { get; set; }
            public FakeReactionType Received { get; private set; } = FakeReactionType.Special;

            private bool ReactionReady(FakeReactionType reaction)
            {
                Received = reaction;
                return Result;
            }
        }

        private sealed class WrongSignatureFacility
        {
            public bool ReactionReady(int reaction) => true;
        }

        private sealed class ThrowingFacility
        {
            public bool ReactionReady(FakeReactionType reaction) =>
                throw new InvalidOperationException("scene is busy");
        }

        [Fact]
        public void InvokesReactionReadyWithNormalEnumValue()
        {
            var target = new FakeFacility { Result = true };
            var accepted = NativeReactionInvoker.TryInvoke(target.GetType(), target, out var error);
            Assert.True(accepted);
            Assert.Equal(FakeReactionType.Normal, target.Received);
            Assert.Equal(string.Empty, error);
        }

        [Fact]
        public void PropagatesFalseWithoutTreatingItAsReflectionError()
        {
            var target = new FakeFacility { Result = false };
            Assert.False(NativeReactionInvoker.TryInvoke(target.GetType(), target, out var error));
            Assert.Equal(string.Empty, error);
        }

        [Fact]
        public void RejectsWrongSignature()
        {
            var target = new WrongSignatureFacility();
            Assert.False(NativeReactionInvoker.TryInvoke(target.GetType(), target, out var error));
            Assert.NotEmpty(error);
        }

        [Fact]
        public void ConvertsTargetExceptionIntoError()
        {
            var target = new ThrowingFacility();
            Assert.False(NativeReactionInvoker.TryInvoke(target.GetType(), target, out var error));
            Assert.Contains("scene is busy", error);
        }
    }
}
