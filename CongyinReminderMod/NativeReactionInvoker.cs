using System;
using System.Linq;
using System.Reflection;

namespace CongyinReminderMod
{
    internal static class NativeReactionInvoker
    {
        public static bool TryInvoke(Type facilityType, object target, out string error)
        {
            error = string.Empty;
            try
            {
                var methods = facilityType
                    .GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
                    .Where(candidate =>
                    {
                        if (candidate.Name != "ReactionReady" || candidate.ReturnType != typeof(bool))
                            return false;
                        var parameters = candidate.GetParameters();
                        return parameters.Length == 1 && parameters[0].ParameterType.IsEnum;
                    })
                    .ToArray();
                if (methods.Length != 1)
                {
                    error = methods.Length == 0
                        ? "找不到 bool ReactionReady(enum)"
                        : "ReactionReady(enum) 签名不唯一";
                    return false;
                }

                var parameterType = methods[0].GetParameters()[0].ParameterType;
                object click;
                try
                {
                    var clickName = Enum.GetNames(parameterType)
                        .FirstOrDefault(name => string.Equals(name, "Click", StringComparison.Ordinal));
                    if (clickName == null)
                    {
                        error = "ReactionReady 枚举参数缺少 Click 成员";
                        return false;
                    }
                    click = Enum.Parse(parameterType, clickName, false);
                }
                catch (Exception exception)
                {
                    error = "无法解析 ReactionReady 枚举成员 Click: " + exception.Message;
                    return false;
                }

                var result = methods[0].Invoke(target, new[] { click });
                if (result is bool accepted)
                    return accepted;
                error = "ReactionReady 返回了空值或非 bool 值";
                return false;
            }
            catch (Exception exception)
            {
                var unwrapped = exception is TargetInvocationException invocation && invocation.InnerException != null
                    ? invocation.InnerException
                    : exception;
                error = unwrapped.Message;
                return false;
            }
        }
    }
}
