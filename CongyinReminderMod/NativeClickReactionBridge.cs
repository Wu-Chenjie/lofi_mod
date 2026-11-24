using System;
using BepInEx.Logging;
using UnityEngine;

namespace CongyinReminderMod
{
    internal sealed class NativeClickReactionBridge
    {
        private const string FacilityTypeName = "Bulbul.FacilityClickHeroine";
        private readonly ManualLogSource _log;
        private NativeReactionInvoker? _reaction;
        private string _lastFailure = string.Empty;
        private float _lastFailureAt = -999f;

        public NativeClickReactionBridge(ManualLogSource log)
        {
            _log = log;
        }

        public bool TryReact()
        {
            try
            {
                return TryReactCore();
            }
            catch (Exception exception)
            {
                Warn("原生点击反应调用异常: " + exception.Message);
                return false;
            }
        }

        private bool TryReactCore()
        {
            if (_reaction == null)
            {
                var type = Type.GetType(FacilityTypeName + ", Assembly-CSharp", false);
                if (type == null)
                {
                    Warn("找不到游戏类型 " + FacilityTypeName);
                    return false;
                }
                _reaction = NativeReactionInvoker.Resolve(type, out var resolutionError);
                if (_reaction == null)
                {
                    Warn(resolutionError);
                    return false;
                }
                _log.LogInfo("已解析聪音原生点击反应: " + type.FullName + ".ReactionReady(Click)");
            }

            var target = UnityEngine.Object.FindObjectOfType(_reaction.FacilityType);
            if (target == null)
            {
                Warn("当前场景没有 " + FacilityTypeName + " 实例");
                return false;
            }
            if (!_reaction.TryInvoke(target, out var error))
            {
                Warn(error.Length > 0 ? error : "ReactionReady(Click) 当前返回 false");
                return false;
            }

            _log.LogInfo("游戏已接受聪音点击提醒");
            _lastFailure = string.Empty;
            return true;
        }

        private void Warn(string message)
        {
            var now = Time.realtimeSinceStartup;
            if (!string.Equals(message, _lastFailure, StringComparison.Ordinal) || now - _lastFailureAt >= 30f)
            {
                _log.LogWarning("原生点击反应不可用，回退现有提示音: " + message);
                _lastFailure = message;
                _lastFailureAt = now;
            }
        }
    }
}
