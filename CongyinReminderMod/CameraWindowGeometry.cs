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
            ValidateFinite(dragDeltaX, nameof(dragDeltaX));
            ValidateFinite(dragDeltaY, nameof(dragDeltaY));
            ValidateRect(start, nameof(start));
            ValidateFitArguments(
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight);
            var safeScreenWidth = Math.Max(1f, screenWidth);
            var safeScreenHeight = Math.Max(1f, screenHeight);
            var anchor = start.X >= 0f
                && start.Y >= 0f
                && start.Right <= safeScreenWidth
                && start.Bottom <= safeScreenHeight
                ? start
                : FitToScreen(
                    start,
                    screenWidth,
                    screenHeight,
                    minContentHeight,
                    chromeHeight);
            var widthDeltaFromY = dragDeltaY * AspectRatio;
            var dominantDelta = Math.Abs(dragDeltaX) >= Math.Abs(widthDeltaFromY)
                ? dragDeltaX
                : widthDeltaFromY;
            var requestedWidth = anchor.Width + dominantDelta;
            var maximumWidth = Math.Min(
                safeScreenWidth - anchor.X,
                (safeScreenHeight - anchor.Y) * AspectRatio);
            var preferredMinimumWidth = Math.Max(
                1f,
                minContentHeight + chromeHeight) * AspectRatio;
            var minimumWidth = Math.Min(preferredMinimumWidth, maximumWidth);
            var width = Clamp(requestedWidth, minimumWidth, maximumWidth);
            return new CameraWindowRect(
                anchor.X,
                anchor.Y,
                width,
                width / AspectRatio);
        }

        public static CameraWindowRect FitToScreen(
            CameraWindowRect rect,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            ValidateRect(rect, nameof(rect));
            ValidateFitArguments(
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight);
            // Unity may briefly report a non-positive screen during a display
            // transition. Fit against 1x1 without mutating stored layout intent.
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

        internal static void ValidateRect(
            CameraWindowRect rect,
            string parameterName)
        {
            if (!IsFinite(rect.X)
                || !IsFinite(rect.Y)
                || !IsFinite(rect.Width)
                || !IsFinite(rect.Height)
                || rect.Width <= 0f
                || rect.Height <= 0f
                || !IsFinite(rect.Right)
                || !IsFinite(rect.Bottom))
            {
                throw new ArgumentOutOfRangeException(parameterName);
            }
        }

        private static void ValidateFinite(float value, string parameterName)
        {
            if (!IsFinite(value))
                throw new ArgumentOutOfRangeException(parameterName);
        }

        private static void ValidateFitArguments(
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            ValidateFinite(screenWidth, nameof(screenWidth));
            ValidateFinite(screenHeight, nameof(screenHeight));
            ValidateNonNegativeFinite(
                minContentHeight,
                nameof(minContentHeight));
            ValidateNonNegativeFinite(chromeHeight, nameof(chromeHeight));
        }

        private static void ValidateNonNegativeFinite(
            float value,
            string parameterName)
        {
            ValidateFinite(value, parameterName);
            if (value < 0f)
                throw new ArgumentOutOfRangeException(parameterName);
        }

        private static bool IsFinite(float value) =>
            !float.IsNaN(value) && !float.IsInfinity(value);
    }

    internal sealed class CameraWindowLayoutState
    {
        private readonly Dictionary<int, CameraWindowRect> _manualRects =
            new Dictionary<int, CameraWindowRect>();

        public CameraWindowRect Resolve(
            int cameraIndex,
            CameraWindowRect defaultRect,
            float screenWidth,
            float screenHeight,
            float minContentHeight,
            float chromeHeight)
        {
            CameraWindowGeometry.ValidateRect(
                defaultRect,
                nameof(defaultRect));
            var source = _manualRects.TryGetValue(cameraIndex, out var stored)
                ? stored
                : defaultRect;
            return CameraWindowGeometry.FitToScreen(
                source,
                screenWidth,
                screenHeight,
                minContentHeight,
                chromeHeight);
        }

        public void Store(
            int cameraIndex,
            CameraWindowRect rect,
            bool manuallyAdjusted)
        {
            CameraWindowGeometry.ValidateRect(rect, nameof(rect));
            if (manuallyAdjusted)
            {
                _manualRects[cameraIndex] = rect;
                return;
            }

            _manualRects.Remove(cameraIndex);
        }

        public bool IsManual(int cameraIndex) =>
            _manualRects.ContainsKey(cameraIndex);

        public void Remove(int cameraIndex)
        {
            _manualRects.Remove(cameraIndex);
        }

        public void Reset()
        {
            _manualRects.Clear();
        }
    }
}
