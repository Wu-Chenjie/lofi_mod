using System;
using System.Linq;
using System.Reflection;
using BepInEx.Logging;
using UnityEngine;

namespace CongyinReminderMod
{
    internal sealed class NativeClickReactionBridge
    {
        private const string FacilityTypeName = "Bulbul.FacilityClickHeroine";
        private readonly ManualLogSource _log;
        private Type? _facilityType;
        private MethodInfo? _reactionReady;
        private bool _metadataLogged;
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
                var unwrapped = exception is TargetInvocationException invocation && invocation.InnerException != null
                    ? invocation.InnerException
                    : exception;
                Warn("原生点击反应调用异常: " + unwrapped.Message);
                return false;
            }
        }

        private bool TryReactCore()
        {
            if (!TryResolveMetadata(out var error))
            {
                Warn(error);
                return false;
            }

            var target = UnityEngine.Object.FindObjectOfType(_facilityType!);
            if (target == null)
            {
                Warn("当前场景没有 " + FacilityTypeName + " 实例");
                return false;
            }

            if (!NativeReactionInvoker.TryInvoke(_facilityType!, target, out error))
            {
                Warn(error.Length > 0 ? error : "ReactionReady(Click) 当前返回 false");
                return false;
            }

            _lastFailure = string.Empty;
            return true;
        }

        private bool TryResolveMetadata(out string error)
        {
            error = string.Empty;
            if (_facilityType != null && _reactionReady != null)
                return true;

            _facilityType = AppDomain.CurrentDomain.GetAssemblies()
                .Select(assembly => assembly.GetType(FacilityTypeName, false))
                .FirstOrDefault(type => type != null);
            if (_facilityType == null)
            {
                error = "找不到游戏类型 " + FacilityTypeName;
                return false;
            }

            var candidates = _facilityType
                .GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
                .Where(method => method.Name == "ReactionReady" && method.ReturnType == typeof(bool))
                .Where(method =>
                {
                    var parameters = method.GetParameters();
                    return parameters.Length == 1 && parameters[0].ParameterType.IsEnum;
                })
                .ToArray();
            if (candidates.Length != 1)
            {
                _facilityType = null;
                error = candidates.Length == 0
                    ? "找不到 bool ReactionReady(enum)"
                    : "ReactionReady(enum) 签名不唯一";
                return false;
            }
            _reactionReady = candidates[0];
            if (!_metadataLogged)
            {
                _metadataLogged = true;
                _log.LogInfo("已解析聪音原生点击反应: " + _facilityType.FullName + "." + _reactionReady.Name + "(Click)");
            }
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
