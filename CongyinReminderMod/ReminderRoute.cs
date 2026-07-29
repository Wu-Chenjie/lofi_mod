using System;

namespace CongyinReminderMod
{
    internal static class ReminderRoute
    {
        public static bool ShouldTryNativeClick(string behavior) =>
            string.Equals(behavior, "phone", StringComparison.Ordinal) ||
            string.Equals(behavior, "lying", StringComparison.Ordinal);
    }
}
