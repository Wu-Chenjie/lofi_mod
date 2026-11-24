using System.Collections.Concurrent;
using System.IO;
using BepInEx;
using UnityEngine;

namespace CongyinReminderMod
{
    [BepInPlugin(PluginId, PluginName, PluginVersion)]
    public sealed class Plugin : BaseUnityPlugin
    {
        public const string PluginId = "com.lofi.congyin-reminder";
        public const string PluginName = "Congyin Reminder";
        public const string PluginVersion = "2.2.0";

        private readonly ConcurrentQueue<ServerMessage> _messages = new ConcurrentQueue<ServerMessage>();
        private readonly ConcurrentDictionary<int, CameraFrame> _latestFrames = new ConcurrentDictionary<int, CameraFrame>();
        private ModSettings? _settings;
        private WsClient? _client;
        private GameDetectorSession? _detectorSession;
        private ReminderPlayer? _player;
        private VideoCallOverlay? _videoCall;
        private volatile bool _connected;
        private string _phase = "focus";
        private float _lastServerMessageAt = -999f;
        private bool _cameraReady;

        private void Awake()
        {
            _settings = new ModSettings(Config);
            _player = new ReminderPlayer(this, Logger, _settings);
            _videoCall = new VideoCallOverlay(Logger, _settings);
            if (Application.platform == RuntimePlatform.WindowsPlayer && _settings.AutoStartDetector.Value)
                _detectorSession = new GameDetectorSession(Logger, Path.GetDirectoryName(Info.Location)!);
            _client = new WsClient(
                Logger,
                () => _settings.ServerUrl.Value,
                () => _settings.ReconnectSeconds.Value,
                message => _messages.Enqueue(message),
                () => _settings.ShowCameraVideo.Value,
                frame => _latestFrames[frame.CameraIndex] = frame,
                connected => _connected = connected,
                endpoint => _detectorSession?.StartIfLocal(endpoint));
            _client.Start();
            Logger.LogInfo(
                $"聪音摸鱼提醒 {PluginVersion} 已启动，游戏 {Application.version}，Unity {Application.unityVersion}，调试热键" +
                (_settings.EnableDebugHotkeys.Value ? "已启用（F8/F9）" : "已关闭"));
        }

        private void Update()
        {
            if (_settings == null || _player == null) return;
            while (_messages.TryDequeue(out var message))
            {
                _lastServerMessageAt = Time.realtimeSinceStartup;
                if (message.Type == "heartbeat")
                {
                    _cameraReady = message.CameraReady;
                    _videoCall?.SetActiveCameras(message.CameraIndexes);
                }
                else if (message.Type == "event" || message.Type == "state")
                    _cameraReady = true;
                if (!string.IsNullOrEmpty(message.State))
                    _phase = message.State;
                _player.Handle(message);
            }
            foreach (var pending in _latestFrames)
            {
                if (_latestFrames.TryRemove(pending.Key, out var frame))
                    _videoCall?.UpdateFrame(frame);
            }
            if (_settings.EnableDebugHotkeys.Value && Input.GetKeyDown(_settings.TestKey.Value))
            {
                _player.Handle(new ServerMessage
                {
                    Type = "event",
                    Event = "slacking_detected",
                    Behavior = "phone",
                    Confidence = 1f,
                    DurationSec = 10f
                });
            }
            if (_settings.EnableDebugHotkeys.Value && Input.GetKeyDown(_settings.ResetVideoLayoutKey.Value))
                _videoCall?.ResetLayout();
        }

        private void OnGUI()
        {
            var heartbeatFresh = Time.realtimeSinceStartup - _lastServerMessageAt < 15f;
            var videoHeight = _videoCall?.Draw() ?? 0f;
            _player?.DrawOverlay(_connected && heartbeatFresh && _cameraReady, _phase, videoHeight);
        }

        private void OnDestroy()
        {
            _client?.Dispose();
            _detectorSession?.Dispose();
            _videoCall?.Dispose();
        }
    }
}
