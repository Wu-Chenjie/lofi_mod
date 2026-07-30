using System;
using System.Collections.Generic;
using BepInEx.Logging;
using UnityEngine;

namespace CongyinReminderMod
{
    internal sealed class VideoCallOverlay : IDisposable
    {
        private const float Margin = 10f;
        private const float HeaderHeight = 24f;
        private const float BottomInset = 3f;
        private const float ChromeHeight = HeaderHeight + BottomInset;
        private const float MinContentHeight = 100f;
        private const float ResizeHandleSize = 18f;
        private readonly ManualLogSource _log;
        private readonly ModSettings _settings;
        private readonly Dictionary<int, Texture2D> _textures = new Dictionary<int, Texture2D>();
        private readonly HashSet<int> _activeCameras = new HashSet<int>();
        private readonly CameraWindowLayoutState _layout = new CameraWindowLayoutState();
        private readonly Dictionary<int, FrameRateTracker> _frameRates =
            new Dictionary<int, FrameRateTracker>();
        private int _resizingCamera = -1;
        private int _resizeControlId = -1;
        private Vector2 _resizeStartMouse;
        private CameraWindowRect _resizeStartRect;

        public VideoCallOverlay(ManualLogSource log, ModSettings settings)
        {
            _log = log;
            _settings = settings;
        }

        public void SetActiveCameras(int[] cameraIndexes)
        {
            _activeCameras.Clear();
            foreach (var cameraIndex in cameraIndexes)
                _activeCameras.Add(cameraIndex);

            var stale = new List<int>();
            foreach (var cameraIndex in _textures.Keys)
            {
                if (!_activeCameras.Contains(cameraIndex))
                    stale.Add(cameraIndex);
            }
            foreach (var cameraIndex in stale)
            {
                UnityEngine.Object.Destroy(_textures[cameraIndex]);
                _textures.Remove(cameraIndex);
                _layout.Remove(cameraIndex);
                _frameRates.Remove(cameraIndex);
                if (_resizingCamera == cameraIndex)
                    CancelResize();
            }
        }

        public void UpdateFrame(CameraFrame frame)
        {
            _activeCameras.Add(frame.CameraIndex);
            if (!_textures.TryGetValue(frame.CameraIndex, out var texture))
            {
                texture = new Texture2D(2, 2, TextureFormat.RGB24, false);
                texture.name = "CongyinCamera" + frame.CameraIndex;
                _textures[frame.CameraIndex] = texture;
            }
            try
            {
                if (!ImageConversion.LoadImage(texture, frame.Jpeg, false))
                {
                    _log.LogWarning("无法解码摄像头 #" + frame.CameraIndex + " 的 JPEG 帧");
                    return;
                }
                if (!_frameRates.TryGetValue(frame.CameraIndex, out var tracker))
                {
                    tracker = new FrameRateTracker();
                    _frameRates[frame.CameraIndex] = tracker;
                }
                tracker.Record(Time.realtimeSinceStartupAsDouble);
            }
            catch (Exception exception)
            {
                _log.LogWarning("更新摄像头画面失败: " + exception.Message);
            }
        }

        public float Draw()
        {
            if (!_settings.ShowCameraVideo.Value || _textures.Count == 0)
                return 0f;

            var cameraIndexes = new List<int>(_textures.Keys);
            cameraIndexes.Sort();
            var configuredHeight = _settings.CameraHeight.Value;
            var targetHeight = float.IsNaN(configuredHeight)
                || float.IsInfinity(configuredHeight)
                    ? MinContentHeight + ChromeHeight
                    : Mathf.Clamp(
                        configuredHeight,
                        MinContentHeight + ChromeHeight,
                        400f);
            var targetWidth = targetHeight * CameraWindowGeometry.AspectRatio;
            var safeScreenWidth = Math.Max(1f, Screen.width);
            var columns = Math.Min(
                cameraIndexes.Count,
                Math.Max(
                    1,
                    Mathf.FloorToInt(
                        (safeScreenWidth - Margin) / (targetWidth + Margin)))
            );
            var rows = Mathf.CeilToInt((float)cameraIndexes.Count / columns);
            var availableWidth = Math.Max(
                1f,
                safeScreenWidth - Margin * (columns + 1));
            var tileWidth = Math.Max(
                1f,
                Math.Min(targetWidth, availableWidth / columns));
            var tileHeight = Math.Max(
                1f,
                tileWidth / CameraWindowGeometry.AspectRatio);
            var contentWidth = columns * tileWidth + (columns - 1) * Margin;
            var startX = (safeScreenWidth - contentWidth) / 2f;

            for (var position = 0; position < cameraIndexes.Count; position++)
            {
                var column = position % columns;
                var row = position / columns;
                var defaultRect = new Rect(
                    startX + column * (tileWidth + Margin),
                    Margin + row * (tileHeight + Margin),
                    tileWidth,
                    tileHeight
                );
                var cameraIndex = cameraIndexes[position];
                var resolved = _layout.Resolve(
                    cameraIndex,
                    FromUnity(defaultRect),
                    Screen.width,
                    Screen.height,
                    MinContentHeight,
                    ChromeHeight);
                var rect = ToUnity(resolved);
                CameraWindowRect? resized = null;
                var now = Time.realtimeSinceStartupAsDouble;
                var fps = _frameRates.TryGetValue(cameraIndex, out var tracker)
                    ? tracker.GetFramesPerSecond(now)
                    : 0.0;
                var title = "● LIVE  ·  CAMERA " + cameraIndex
                    + "  ·  " + fps.ToString("0.0") + " FPS";
                var texture = _textures[cameraIndex];
                var updated = GUI.Window(
                    0x434700 + cameraIndex,
                    rect,
                    _ => resized = DrawCameraWindow(
                        cameraIndex,
                        texture,
                        resolved),
                    title
                );
                var moved = Mathf.Abs(updated.x - rect.x) > 0.1f
                    || Mathf.Abs(updated.y - rect.y) > 0.1f;
                if (moved || resized.HasValue)
                {
                    var finalRect = resized ?? FromUnity(updated);
                    finalRect = CameraWindowGeometry.FitToScreen(
                        finalRect,
                        Screen.width,
                        Screen.height,
                        MinContentHeight,
                        ChromeHeight);
                    _layout.Store(cameraIndex, finalRect, manuallyAdjusted: true);
                }
            }
            return Margin + rows * (tileHeight + Margin);
        }

        private CameraWindowRect? DrawCameraWindow(
            int cameraIndex,
            Texture2D texture,
            CameraWindowRect windowRect)
        {
            var width = windowRect.Width;
            var height = windowRect.Height;
            var viewport = new Rect(
                3f,
                HeaderHeight,
                Math.Max(1f, width - 6f),
                Math.Max(1f, height - ChromeHeight)
            );
            var textureAspect = texture.height > 0
                ? (float)texture.width / texture.height
                : CameraWindowGeometry.AspectRatio;
            var viewportAspect = viewport.width / Math.Max(1f, viewport.height);
            Rect fitted;
            if (textureAspect > viewportAspect)
            {
                var fittedHeight = viewport.width / textureAspect;
                fitted = new Rect(viewport.x, viewport.y + (viewport.height - fittedHeight) / 2f, viewport.width, fittedHeight);
            }
            else
            {
                var fittedWidth = viewport.height * textureAspect;
                fitted = new Rect(viewport.x + (viewport.width - fittedWidth) / 2f, viewport.y, fittedWidth, viewport.height);
            }
            var uv = _settings.MirrorCameraVideo.Value
                ? new Rect(1f, 0f, -1f, 1f)
                : new Rect(0f, 0f, 1f, 1f);
            GUI.DrawTextureWithTexCoords(fitted, texture, uv, true);

            var handle = new Rect(
                width - ResizeHandleSize,
                height - ResizeHandleSize,
                ResizeHandleSize,
                ResizeHandleSize);
            GUI.Box(handle, string.Empty);
            var current = Event.current;
            var controlId = GUIUtility.GetControlID(
                0x434800 + cameraIndex,
                FocusType.Passive,
                handle);
            var screenMouse = new Vector2(
                windowRect.X + current.mousePosition.x,
                windowRect.Y + current.mousePosition.y);

            if (_resizingCamera == cameraIndex
                && _resizeControlId >= 0
                && GUIUtility.hotControl != _resizeControlId)
            {
                CancelResize();
            }

            if (current.type == EventType.MouseDown
                && current.button == 0
                && handle.Contains(current.mousePosition))
            {
                _resizingCamera = cameraIndex;
                _resizeControlId = controlId;
                _resizeStartMouse = screenMouse;
                _resizeStartRect = windowRect;
                GUIUtility.hotControl = controlId;
                current.Use();
                return null;
            }

            if (_resizingCamera == cameraIndex
                && GUIUtility.hotControl == _resizeControlId
                && current.type == EventType.MouseDrag)
            {
                var delta = screenMouse - _resizeStartMouse;
                var resized = CameraWindowGeometry.ResizeFromBottomRight(
                    _resizeStartRect,
                    delta.x,
                    delta.y,
                    Screen.width,
                    Screen.height,
                    MinContentHeight,
                    ChromeHeight);
                current.Use();
                return resized;
            }

            if (_resizingCamera == cameraIndex
                && GUIUtility.hotControl == _resizeControlId
                && current.type == EventType.MouseUp)
            {
                var delta = screenMouse - _resizeStartMouse;
                var resized = CameraWindowGeometry.ResizeFromBottomRight(
                    _resizeStartRect,
                    delta.x,
                    delta.y,
                    Screen.width,
                    Screen.height,
                    MinContentHeight,
                    ChromeHeight);
                CancelResize();
                current.Use();
                return resized;
            }

            if (_resizingCamera != cameraIndex)
                GUI.DragWindow(new Rect(0f, 0f, width, HeaderHeight));
            return null;
        }

        private static CameraWindowRect FromUnity(Rect rect) =>
            new CameraWindowRect(rect.x, rect.y, rect.width, rect.height);

        private static Rect ToUnity(CameraWindowRect rect) =>
            new Rect(rect.X, rect.Y, rect.Width, rect.Height);

        private void CancelResize()
        {
            if (_resizeControlId >= 0
                && GUIUtility.hotControl == _resizeControlId)
            {
                GUIUtility.hotControl = 0;
            }
            _resizeControlId = -1;
            _resizingCamera = -1;
        }

        public void ResetLayout()
        {
            _layout.Reset();
            CancelResize();
            _log.LogInfo("已恢复视频窗口默认排列和大小");
        }

        public void Dispose()
        {
            foreach (var texture in _textures.Values)
                UnityEngine.Object.Destroy(texture);
            _textures.Clear();
            _activeCameras.Clear();
            _layout.Reset();
            _frameRates.Clear();
            CancelResize();
        }
    }
}
