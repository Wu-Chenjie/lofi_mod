using System;
using Xunit;

namespace CongyinReminderMod
{
    public sealed class NativeReactionInvokerTests
    {
        private enum FakeReactionType
        {
            Click = 7,
            HeroineSelf = 1
        }

        private enum MissingClickReactionType
        {
            LegacyZeroAlias = 0,
            HeroineSelf = 1
        }

        private sealed class FakeFacility
        {
            public bool Result { get; set; }
            public FakeReactionType Received { get; private set; } = FakeReactionType.HeroineSelf;

            private bool ReactionReady(FakeReactionType reaction)
            {
                Received = reaction;
                return Result;
            }
        }

        private sealed class MissingClickFacility
        {
            public bool Invoked { get; private set; }

            public bool ReactionReady(MissingClickReactionType reaction)
            {
                Invoked = true;
                return true;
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
        public void InvokesReactionReadyWithClickEnumMember()
        {
            var target = new FakeFacility { Result = true };
            var accepted = NativeReactionInvoker.Resolve(target.GetType(), out _)!.TryInvoke(target, out var error);
            Assert.True(accepted);
            Assert.Equal(FakeReactionType.Click, target.Received);
            Assert.Equal(string.Empty, error);
        }

        [Fact]
        public void RejectsEnumWithoutNamedClickMemberEvenWhenItHasZeroValue()
        {
            var target = new MissingClickFacility();

            Assert.Null(NativeReactionInvoker.Resolve(target.GetType(), out var error));
            Assert.False(target.Invoked);
            Assert.Contains("Click", error);
        }

        [Fact]
        public void PropagatesFalseWithoutTreatingItAsReflectionError()
        {
            var target = new FakeFacility { Result = false };
            Assert.False(NativeReactionInvoker.Resolve(target.GetType(), out _)!.TryInvoke(target, out var error));
            Assert.Equal(string.Empty, error);
        }

        [Fact]
        public void RejectsWrongSignature()
        {
            var target = new WrongSignatureFacility();
            Assert.Null(NativeReactionInvoker.Resolve(target.GetType(), out var error));
            Assert.NotEmpty(error);
        }

        [Fact]
        public void ConvertsTargetExceptionIntoError()
        {
            var target = new ThrowingFacility();
            Assert.False(NativeReactionInvoker.Resolve(target.GetType(), out _)!.TryInvoke(target, out var error));
            Assert.Contains("scene is busy", error);
        }
    }
}
