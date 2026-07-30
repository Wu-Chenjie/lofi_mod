using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using BepInEx;
using BepInEx.Logging;
using UnityEngine;
using UnityEngine.Networking;

namespace CongyinReminderMod
{
    internal sealed class ReminderPlayer
    {
        private readonly BaseUnityPlugin _owner;
        private readonly ManualLogSource _log;
        private readonly ModSettings _settings;
        private readonly GameApiBridge _bridge;
        private readonly NativeClickReactionBridge _nativeClick;
        private readonly AudioSource _audio;
        private readonly Dictionary<string, AudioClip> _clips = new Dictionary<string, AudioClip>();
        private AudioClip? _fallbackClip;
        private string _overlay = string.Empty;
        private float _overlayUntil;

        public ReminderPlayer(BaseUnityPlugin owner, ManualLogSource log, ModSettings settings)
        {
            _owner = owner;
            _log = log;
            _settings = settings;
            _bridge = new GameApiBridge(log, settings);
            _nativeClick = new NativeClickReactionBridge(log);
            _audio = owner.gameObject.AddComponent<AudioSource>();
            _audio.playOnAwake = false;
            _audio.ignoreListenerPause = true;
        }

        public void Handle(ServerMessage message)
        {
            if (!_settings.Enabled.Value || message.Type != "event")
                return;
            var text = MessageFor(message.Behavior);
            _overlay = "聪音：" + text;
            _overlayUntil = Time.unscaledTime + Math.Max(1f, _settings.OverlaySeconds.Value);
            _log.LogInfo($"收到提醒 {message.Behavior}，持续 {message.DurationSec:0.0}s，置信度 {message.Confidence:0.00}");

            ReminderDispatcher.Dispatch(
                message.Behavior,
                _nativeClick.TryReact,
                () => { _bridge.TryTriggerAnimation(message.Behavior); },
                () => _bridge.TryPlayVoice(message.Behavior),
                () => PlayLegacyAudio(message.Behavior));
        }

        private void PlayLegacyAudio(string behavior)
        {
            var path = ResolveAudioPath(_settings.AudioFor(behavior));
            if (path != null)
                _owner.StartCoroutine(PlayAudio(path));
            else
                PlayFallbackChime();
        }

        public void DrawOverlay(bool connected, string phase, float topOffset = 0f)
        {
            if (!_settings.ShowOverlay.Value)
                return;
            var status = connected ? "检测在线" : "检测离线（自动重连中）";
            GUI.Box(new Rect(Screen.width - 225, 12 + topOffset, 205, 28), $"聪音提醒 · {status} · {phase}");
            if (Time.unscaledTime <= _overlayUntil && _overlay.Length > 0)
            {
                var style = new GUIStyle(GUI.skin.box)
                {
                    alignment = TextAnchor.MiddleCenter,
                    fontSize = 18,
                    wordWrap = true
                };
                GUI.Box(new Rect(Screen.width - 430, 50 + topOffset, 410, 82), _overlay, style);
            }
        }

        private IEnumerator PlayAudio(string path)
        {
            AudioClip clip;
            if (!_clips.TryGetValue(path, out clip))
            {
                using (var request = UnityWebRequestMultimedia.GetAudioClip(new Uri(path).AbsoluteUri, AudioTypeFor(path)))
                {
                    yield return request.SendWebRequest();
                    if (request.result == UnityWebRequest.Result.ConnectionError ||
                        request.result == UnityWebRequest.Result.ProtocolError)
                    {
                        _log.LogWarning("提示音加载失败: " + request.error + " (" + path + ")");
                        PlayFallbackChime();
                        yield break;
                    }
                    clip = DownloadHandlerAudioClip.GetContent(request);
                    _clips[path] = clip;
                }
            }
            _audio.volume = Mathf.Clamp01(_settings.Volume.Value);
            _audio.PlayOneShot(clip);
        }

        private void PlayFallbackChime()
        {
            if (_fallbackClip == null)
            {
                const int sampleRate = 44100;
                const float duration = 0.32f;
                var samples = new float[(int)(sampleRate * duration)];
                for (var index = 0; index < samples.Length; index++)
                {
                    var time = (float)index / sampleRate;
                    var frequency = time < duration / 2 ? 659.25f : 880f;
                    var envelope = Mathf.Sin(Mathf.PI * index / samples.Length) * 0.18f;
                    samples[index] = Mathf.Sin(2f * Mathf.PI * frequency * time) * envelope;
                }
                _fallbackClip = AudioClip.Create("CongyinReminderChime", samples.Length, 1, sampleRate, false);
                _fallbackClip.SetData(samples, 0);
            }
            _audio.volume = Mathf.Clamp01(_settings.Volume.Value);
            _audio.PlayOneShot(_fallbackClip);
        }

        private static string? ResolveAudioPath(string configured)
        {
            if (string.IsNullOrWhiteSpace(configured)) return null;
            var path = Path.IsPathRooted(configured)
                ? configured
                : Path.Combine(Paths.PluginPath, "CongyinReminder", configured);
            return File.Exists(path) ? Path.GetFullPath(path) : null;
        }

        private static AudioType AudioTypeFor(string path)
        {
            switch (Path.GetExtension(path).ToLowerInvariant())
            {
                case ".ogg": return AudioType.OGGVORBIS;
                case ".wav": return AudioType.WAV;
                case ".mp3": return AudioType.MPEG;
                default: return AudioType.UNKNOWN;
            }
        }

        private static string MessageFor(string behavior)
        {
            switch (behavior)
            {
                case "phone": return "手机先放一放，回来陪我专注吧。";
                case "lying": return "不要趴着啦，坐起来活动一下肩颈。";
                case "away": return "休息好了吗？该回到座位啦。";
                case "sit_too_long": return "已经专注很久了，起来走一走吧。";
                default: return "该回到专注状态啦。";
            }
        }
    }
}
