using System;
using System.Linq;
using System.Reflection;
using BepInEx.Logging;
using UnityEngine;

namespace CongyinReminderMod
{
    internal sealed class GameApiBridge
    {
        private readonly ManualLogSource _log;
        private readonly ModSettings _settings;

        public GameApiBridge(ManualLogSource log, ModSettings settings)
        {
            _log = log;
            _settings = settings;
        }

        public bool TryPlayVoice(string behavior)
        {
            var typeName = _settings.VoiceType.Value.Trim();
            var methodName = _settings.VoiceMethod.Value.Trim();
            if (typeName.Length == 0 || methodName.Length == 0)
                return false;

            try
            {
                var type = FindType(typeName);
                if (type == null)
                    throw new MissingMemberException("找不到类型 " + typeName);
                var method = type.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance)
                    .FirstOrDefault(candidate =>
                    {
                        if (candidate.Name != methodName) return false;
                        var parameters = candidate.GetParameters();
                        return parameters.Length == 0 || (parameters.Length == 1 && parameters[0].ParameterType == typeof(string));
                    });
                if (method == null)
                    throw new MissingMethodException(type.FullName, methodName);
                object? target = null;
                if (!method.IsStatic)
                {
                    if (typeof(UnityEngine.Object).IsAssignableFrom(type))
                        target = UnityEngine.Object.FindObjectOfType(type);
                    if (target == null)
                    {
                        var instanceProperty = type.GetProperty("Instance", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static)
                            ?? type.GetProperty("Singleton", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                        target = instanceProperty?.GetValue(null, null);
                    }
                    if (target == null)
                        throw new InvalidOperationException("当前场景没有 " + type.FullName + " 实例或静态 Instance/Singleton");
                }
                var args = method.GetParameters().Length == 0
                    ? Array.Empty<object>()
                    : new object[] { _settings.CueFor(behavior) };
                method.Invoke(target, args);
                return true;
            }
            catch (Exception exception)
            {
                _log.LogWarning("游戏语音桥调用失败，继续使用自定义提示音: " + Unwrap(exception).Message);
                return false;
            }
        }

        public bool TryTriggerAnimation(string behavior)
        {
            var objectName = _settings.AnimatorObject.Value.Trim();
            var trigger = _settings.TriggerFor(behavior).Trim();
            if (objectName.Length == 0 || trigger.Length == 0)
                return false;
            try
            {
                var gameObject = GameObject.Find(objectName);
                if (gameObject == null)
                    throw new InvalidOperationException("找不到场景对象 " + objectName);
                var animator = gameObject.GetComponent<Animator>();
                if (animator == null)
                    throw new InvalidOperationException(objectName + " 没有 Animator 组件");
                animator.SetTrigger(trigger);
                return true;
            }
            catch (Exception exception)
            {
                _log.LogWarning("动画桥调用失败: " + exception.Message);
                return false;
            }
        }

        private static Type? FindType(string name)
        {
            foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
            {
                var exact = assembly.GetType(name, false);
                if (exact != null) return exact;
                try
                {
                    var simple = assembly.GetTypes().FirstOrDefault(type => type.Name == name);
                    if (simple != null) return simple;
                }
                catch (ReflectionTypeLoadException exception)
                {
                    var partial = exception.Types.FirstOrDefault(type => type != null && type.Name == name);
                    if (partial != null) return partial;
                }
            }
            return null;
        }

        private static Exception Unwrap(Exception exception) =>
            exception is TargetInvocationException invocation && invocation.InnerException != null
                ? invocation.InnerException
                : exception;
    }
}
