using System;

namespace CongyinReminderMod
{
    internal static class ReminderDispatcher
    {
        public static void Dispatch(
            string behavior,
            Func<bool> tryNativeClick,
            Action triggerAnimation,
            Func<bool> tryPlayVoice,
            Action playAudio)
        {
            if (ReminderRoute.ShouldTryNativeClick(behavior))
            {
                try
                {
                    if (tryNativeClick())
                        return;
                }
                catch (Exception)
                {
                    // Native feedback must never prevent the existing fallback chain.
                }
            }

            triggerAnimation();
            if (!tryPlayVoice())
                playAudio();
        }
    }
}
