using System;
using System.Collections.Generic;

namespace CongyinReminderMod
{
    internal readonly struct CameraWindowRect
    {
        public float X { get; }
        public float Y { get; }
        public float Width { get; }
        public float Height { get; }
        public float Right => X + Width;
        public float Bottom => Y + Height;

        public CameraWindowRect(float x, float y, float width, float height)
        {
            X = x;
            Y = y;
            Width = width;
            Height = height;
        }
    }

    internal static class CameraWindowGeometry
    {
        public const float AspectRatio = 16f / 9f;

        public static CameraWindowRect ResizeFromBottomRight(
            CameraWindowRect start,
            float dragDeltaX,
            float dragDeltaY,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            var widthDeltaFromY = dragDeltaY * AspectRatio;
            var dominantDelta = Math.Abs(dragDeltaX) >= Math.Abs(widthDeltaFromY)
                ? dragDeltaX
                : widthDeltaFromY;
            var requestedWidth = start.Width + dominantDelta;
            var requested = new CameraWindowRect(
                start.X,
                start.Y,
                requestedWidth,
                requestedWidth / AspectRatio);
            return FitToScreen(
                requested,
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight);
        }

        public static CameraWindowRect FitToScreen(
            CameraWindowRect rect,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            var safeScreenWidth = Math.Max(1f, screenWidth);
            var safeScreenHeight = Math.Max(1f, screenHeight);
            var maximumWidth = Math.Min(
                safeScreenWidth,
                safeScreenHeight * AspectRatio);
            var preferredMinimumWidth = Math.Max(
                1f,
                minContentHeight + chromeHeight) * AspectRatio;
            var minimumWidth = Math.Min(preferredMinimumWidth, maximumWidth);
            var width = Clamp(rect.Width, minimumWidth, maximumWidth);
            var height = width / AspectRatio;
            var x = Clamp(rect.X, 0f, Math.Max(0f, safeScreenWidth - width));
            var y = Clamp(rect.Y, 0f, Math.Max(0f, safeScreenHeight - height));
            return new CameraWindowRect(x, y, width, height);
        }

        private static float Clamp(float value, float minimum, float maximum) =>
            Math.Max(minimum, Math.Min(maximum, value));
    }

    internal sealed class CameraWindowLayoutState
    {
        private readonly Dictionary<int, CameraWindowRect> _rects =
            new Dictionary<int, CameraWindowRect>();
        private readonly HashSet<int> _manual = new HashSet<int>();

        public CameraWindowRect Resolve(
            int cameraIndex,
            CameraWindowRect defaultRect,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            var source = _manual.Contains(cameraIndex)
                && _rects.TryGetValue(cameraIndex, out var stored)
                    ? stored
                    : defaultRect;
            var fitted = CameraWindowGeometry.FitToScreen(
                source,
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight);
            _rects[cameraIndex] = fitted;
            return fitted;
        }

        public void Store(
            int cameraIndex,
            CameraWindowRect rect,
            bool manuallyAdjusted)
        {
            _rects[cameraIndex] = rect;
            if (manuallyAdjusted)
                _manual.Add(cameraIndex);
        }

        public bool IsManual(int cameraIndex) => _manual.Contains(cameraIndex);

        public void Remove(int cameraIndex)
        {
            _rects.Remove(cameraIndex);
            _manual.Remove(cameraIndex);
        }

        public void Reset()
        {
            _rects.Clear();
            _manual.Clear();
        }
    }
}
