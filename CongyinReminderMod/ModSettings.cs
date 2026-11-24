using BepInEx.Configuration;
using UnityEngine;

namespace CongyinReminderMod
{
    internal sealed class ModSettings
    {
        public ConfigEntry<string> ServerUrl { get; }
        public ConfigEntry<float> ReconnectSeconds { get; }
        public ConfigEntry<bool> AutoStartDetector { get; }
        public ConfigEntry<bool> Enabled { get; }
        public ConfigEntry<bool> ShowOverlay { get; }
        public ConfigEntry<float> OverlaySeconds { get; }
        public ConfigEntry<float> Volume { get; }
        public ConfigEntry<KeyCode> TestKey { get; }
        public ConfigEntry<bool> EnableDebugHotkeys { get; }
        public ConfigEntry<bool> ShowCameraVideo { get; }
        public ConfigEntry<float> CameraHeight { get; }
        public ConfigEntry<bool> MirrorCameraVideo { get; }
        public ConfigEntry<KeyCode> ResetVideoLayoutKey { get; }

        public ConfigEntry<string> PhoneAudio { get; }
        public ConfigEntry<string> LyingAudio { get; }
        public ConfigEntry<string> AwayAudio { get; }
        public ConfigEntry<string> SitAudio { get; }

        public ConfigEntry<string> VoiceType { get; }
        public ConfigEntry<string> VoiceMethod { get; }
        public ConfigEntry<string> PhoneVoiceCue { get; }
        public ConfigEntry<string> LyingVoiceCue { get; }
        public ConfigEntry<string> AwayVoiceCue { get; }
        public ConfigEntry<string> SitVoiceCue { get; }

        public ConfigEntry<string> AnimatorObject { get; }
        public ConfigEntry<string> PhoneAnimatorTrigger { get; }
        public ConfigEntry<string> LyingAnimatorTrigger { get; }
        public ConfigEntry<string> AwayAnimatorTrigger { get; }
        public ConfigEntry<string> SitAnimatorTrigger { get; }

        public ModSettings(ConfigFile config)
        {
            ServerUrl = config.Bind("连接", "ServerUrl", "ws://127.0.0.1:8765", "检测端地址");
            ReconnectSeconds = config.Bind("连接", "ReconnectSeconds", 3f, "断线重连间隔");
            AutoStartDetector = config.Bind("连接", "AutoStartDetector", true, "Windows 上随游戏启动和退出本机检测端");
            Enabled = config.Bind("提醒", "Enabled", true, "总开关");
            ShowOverlay = config.Bind("提醒", "ShowOverlay", true, "显示右上角文字角标");
            OverlaySeconds = config.Bind("提醒", "OverlaySeconds", 5f, "角标显示秒数");
            Volume = config.Bind("提醒", "Volume", 0.85f, "自定义提示音音量（0-1）");
            TestKey = config.Bind("调试", "TestKey", KeyCode.F8, "在游戏内模拟一次玩手机提醒");
            EnableDebugHotkeys = config.Bind(
                "调试", "EnableHotkeys", false,
                "启用 F8 测试提醒和 F9 视频布局重置；正常使用保持关闭");
            ShowCameraVideo = config.Bind("视频通话", "Enabled", true, "在游戏画面顶部显示所有摄像头");
            CameraHeight = config.Bind("视频通话", "CameraHeight", 200f, "单个摄像头画面的目标高度");
            MirrorCameraVideo = config.Bind("视频通话", "Mirror", true, "像视频通话一样水平镜像画面");
            ResetVideoLayoutKey = config.Bind("视频通话", "ResetLayoutKey", KeyCode.F9, "恢复摄像头窗口默认排列");

            PhoneAudio = Audio(config, "Phone", "audio/phone.ogg");
            LyingAudio = Audio(config, "Lying", "audio/lying.ogg");
            AwayAudio = Audio(config, "Away", "audio/away.ogg");
            SitAudio = Audio(config, "SitTooLong", "audio/sit_too_long.ogg");

            VoiceType = config.Bind("游戏语音桥", "TypeName", "", "游戏语音管理器的完整类型名；留空禁用");
            VoiceMethod = config.Bind("游戏语音桥", "MethodName", "", "接收一个字符串 cue 或零参数的方法；留空禁用");
            PhoneVoiceCue = Cue(config, "Phone", "");
            LyingVoiceCue = Cue(config, "Lying", "");
            AwayVoiceCue = Cue(config, "Away", "");
            SitVoiceCue = Cue(config, "SitTooLong", "");

            AnimatorObject = config.Bind("动画桥", "GameObject", "", "包含 Animator 的场景对象名/路径；留空禁用");
            PhoneAnimatorTrigger = Trigger(config, "Phone", "");
            LyingAnimatorTrigger = Trigger(config, "Lying", "");
            AwayAnimatorTrigger = Trigger(config, "Away", "");
            SitAnimatorTrigger = Trigger(config, "SitTooLong", "");
        }

        private static ConfigEntry<string> Audio(ConfigFile config, string behavior, string path) =>
            config.Bind("自定义提示音", behavior, path, "相对插件目录或绝对路径；不存在时静默兜底");

        private static ConfigEntry<string> Cue(ConfigFile config, string behavior, string value) =>
            config.Bind("游戏语音桥", behavior + "Cue", value, "传给语音方法的本地资源 cue/id");

        private static ConfigEntry<string> Trigger(ConfigFile config, string behavior, string value) =>
            config.Bind("动画桥", behavior + "Trigger", value, "Animator Trigger 参数名");

        public string AudioFor(string behavior) => Pick(
            behavior, PhoneAudio.Value, LyingAudio.Value, AwayAudio.Value, SitAudio.Value);

        public string CueFor(string behavior) => Pick(
            behavior, PhoneVoiceCue.Value, LyingVoiceCue.Value, AwayVoiceCue.Value, SitVoiceCue.Value);

        public string TriggerFor(string behavior) => Pick(
            behavior, PhoneAnimatorTrigger.Value, LyingAnimatorTrigger.Value, AwayAnimatorTrigger.Value, SitAnimatorTrigger.Value);

        private static string Pick(string behavior, string phone, string lying, string away, string sit)
        {
            switch (behavior)
            {
                case "phone": return phone;
                case "lying": return lying;
                case "away": return away;
                case "sit_too_long": return sit;
                default: return string.Empty;
            }
        }
    }
}
