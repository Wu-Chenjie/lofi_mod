using System;
using System.Collections.Generic;

namespace CongyinReminderMod
{
    internal sealed class FrameRateTracker
    {
        private readonly double _windowSeconds;
        private readonly Queue<double> _arrivals = new Queue<double>();
        private double _latest = double.NegativeInfinity;

        public FrameRateTracker(double windowSeconds = 1.5)
        {
            if (!IsFinite(windowSeconds) || windowSeconds <= 0)
                throw new ArgumentOutOfRangeException(nameof(windowSeconds));
            _windowSeconds = windowSeconds;
        }

        public void Record(double now)
        {
            if (!IsFinite(now))
                throw new ArgumentOutOfRangeException(nameof(now));
            if (now < _latest)
                Reset();
            _arrivals.Enqueue(now);
            _latest = now;
            Prune(now);
        }

        public double GetFramesPerSecond(double now)
        {
            if (!IsFinite(now))
                throw new ArgumentOutOfRangeException(nameof(now));
            if (now < _latest)
                Reset();
            Prune(now);
            if (_arrivals.Count < 2)
                return 0.0;
            var elapsed = _latest - _arrivals.Peek();
            if (elapsed <= 0)
                return 0.0;
            var framesPerSecond = (_arrivals.Count - 1) / elapsed;
            return IsFinite(framesPerSecond) && framesPerSecond >= 0
                ? framesPerSecond
                : 0.0;
        }

        public void Reset()
        {
            _arrivals.Clear();
            _latest = double.NegativeInfinity;
        }

        private void Prune(double now)
        {
            while (_arrivals.Count > 1 && now - _arrivals.Peek() > _windowSeconds)
                _arrivals.Dequeue();
        }

        private static bool IsFinite(double value) =>
            !double.IsNaN(value) && !double.IsInfinity(value);
    }
}
