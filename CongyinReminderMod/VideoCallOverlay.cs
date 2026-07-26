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
        private readonly ManualLogSource _log;
        private readonly ModSettings _settings;
        private readonly Dictionary<int, Texture2D> _textures = new Dictionary<int, Texture2D>();
        private readonly HashSet<int> _activeCameras = new HashSet<int>();
        private readonly Dictionary<int, Rect> _windowRects = new Dictionary<int, Rect>();
        private readonly HashSet<int> _manuallyMoved = new HashSet<int>();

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
                _windowRects.Remove(cameraIndex);
                _manuallyMoved.Remove(cameraIndex);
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
                    _log.LogWarning("无法解码摄像头 #" + frame.CameraIndex + " 的 JPEG 帧");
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
            var targetHeight = Mathf.Clamp(_settings.CameraHeight.Value, 100f, 400f);
            var targetWidth = targetHeight * 16f / 9f;
            var columns = Math.Min(
                cameraIndexes.Count,
                Math.Max(1, Mathf.FloorToInt((Screen.width - Margin) / (targetWidth + Margin)))
            );
            var rows = Mathf.CeilToInt((float)cameraIndexes.Count / columns);
            var tileWidth = Math.Min(
                targetWidth,
                (Screen.width - Margin * (columns + 1)) / columns
            );
            var tileHeight = tileWidth * 9f / 16f;
            var contentWidth = columns * tileWidth + (columns - 1) * Margin;
            var startX = (Screen.width - contentWidth) / 2f;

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
                if (!_windowRects.TryGetValue(cameraIndex, out var rect)
                    || !_manuallyMoved.Contains(cameraIndex))
                    rect = defaultRect;
                rect.width = tileWidth;
                rect.height = tileHeight;
                rect = ClampToScreen(rect);

                var texture = _textures[cameraIndex];
                var updated = GUI.Window(
                    0x434700 + cameraIndex,
                    rect,
                    _ => DrawCameraWindow(texture, tileWidth, tileHeight),
                    "● LIVE  ·  CAMERA " + cameraIndex
                );
                updated = ClampToScreen(updated);
                if (Mathf.Abs(updated.x - rect.x) > 0.1f || Mathf.Abs(updated.y - rect.y) > 0.1f)
                    _manuallyMoved.Add(cameraIndex);
                _windowRects[cameraIndex] = updated;
            }
            return Margin + rows * (tileHeight + Margin);
        }

        private static Rect ClampToScreen(Rect rect)
        {
            rect.x = Mathf.Clamp(rect.x, 0f, Mathf.Max(0f, Screen.width - rect.width));
            rect.y = Mathf.Clamp(rect.y, 0f, Mathf.Max(0f, Screen.height - rect.height));
            return rect;
        }

        private void DrawCameraWindow(Texture2D texture, float width, float height)
        {
            var viewport = new Rect(
                3,
                HeaderHeight,
                Math.Max(1f, width - 6),
                Math.Max(1f, height - HeaderHeight - 3)
            );
            var textureAspect = texture.height > 0 ? (float)texture.width / texture.height : 16f / 9f;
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
            GUI.DragWindow(new Rect(0, 0, width, HeaderHeight));
        }

        public void ResetLayout()
        {
            _manuallyMoved.Clear();
            _windowRects.Clear();
            _log.LogInfo("已恢复视频窗口默认排列");
        }

        public void Dispose()
        {
            foreach (var texture in _textures.Values)
                UnityEngine.Object.Destroy(texture);
            _textures.Clear();
            _activeCameras.Clear();
            _windowRects.Clear();
            _manuallyMoved.Clear();
        }
    }
}
