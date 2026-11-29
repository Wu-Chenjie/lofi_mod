using System;
using System.Reflection;

namespace CongyinReminderMod
{
    internal sealed class NativeReactionInvoker
    {
        private readonly MethodInfo _method;
        private readonly object[] _arguments;
        public Type FacilityType { get; }

        private NativeReactionInvoker(Type facilityType, MethodInfo method, object click)
        {
            FacilityType = facilityType;
            _method = method;
            _arguments = new[] { click };
        }

        public static NativeReactionInvoker? Resolve(Type facilityType, out string error)
        {
            const BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
            MethodInfo? match = null;
            object? click = null;
            foreach (var method in facilityType.GetMethods(flags))
            {
                if (method.Name != "ReactionReady" || method.ReturnType != typeof(bool) || method.ContainsGenericParameters)
                    continue;

                var parameters = method.GetParameters();
                if (parameters.Length != 1 || !parameters[0].ParameterType.IsEnum)
                    continue;

                var enumType = parameters[0].ParameterType;
                if (!Enum.IsDefined(enumType, "Click"))
                    continue;
                if (match != null)
                {
                    error = "ReactionReady(Click) 签名不唯一";
                    return null;
                }
                match = method;
                click = Enum.Parse(enumType, "Click");
            }

            if (match == null)
            {
                error = "找不到含 Click 枚举成员的 bool ReactionReady(enum)";
                return null;
            }
            error = string.Empty;
            return new NativeReactionInvoker(facilityType, match, click!);
        }

        public bool TryInvoke(object target, out string error)
        {
            try
            {
                error = string.Empty;
                return (bool)_method.Invoke(target, _arguments)!;
            }
            catch (TargetInvocationException exception)
            {
                error = (exception.InnerException ?? exception).Message;
                return false;
            }
        }
    }
}
