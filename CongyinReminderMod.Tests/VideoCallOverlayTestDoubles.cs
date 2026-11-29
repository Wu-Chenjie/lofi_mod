namespace UnityEngine;

internal class Object
{
    public static List<Object> Destroyed { get; } = new();

    public static void Destroy(Object target) => Destroyed.Add(target);

    public static void Reset() => Destroyed.Clear();
}

internal sealed class Texture2D : Object
{
    public Texture2D(int width, int height, TextureFormat format, bool mipChain)
    {
        this.width = width;
        this.height = height;
    }

    public string name { get; set; } = string.Empty;
    public int width { get; set; }
    public int height { get; set; }
}

internal enum TextureFormat
{
    RGB24
}

internal static class ImageConversion
{
    public static int LoadCalls { get; private set; }

    public static bool LoadImage(
        Texture2D texture,
        byte[] data,
        bool markNonReadable)
    {
        LoadCalls++;
        texture.width = 16;
        texture.height = 9;
        return true;
    }

    public static void Reset() => LoadCalls = 0;
}

internal static class Application
{
    public static event Action<bool>? focusChanged;

    public static void Reset() => focusChanged = null;
    public static void RaiseFocusChanged(bool hasFocus) =>
        focusChanged?.Invoke(hasFocus);
}

internal static class Time
{
    public static double realtimeSinceStartupAsDouble { get; set; }
}

internal static class Screen
{
    public static int width { get; set; } = 1920;
    public static int height { get; set; } = 1080;
}

internal readonly struct Vector2(float x, float y)
{
    public float x { get; } = x;
    public float y { get; } = y;

    public static Vector2 operator -(Vector2 left, Vector2 right) =>
        new(left.x - right.x, left.y - right.y);
}

internal readonly struct Rect(float x, float y, float width, float height)
{
    public float x { get; } = x;
    public float y { get; } = y;
    public float width { get; } = width;
    public float height { get; } = height;

    public bool Contains(Vector2 point) =>
        point.x >= x && point.x <= x + width
            && point.y >= y && point.y <= y + height;
}

internal static class Mathf
{
    public static float Abs(float value) => Math.Abs(value);
    public static float Clamp(float value, float minimum, float maximum) =>
        Math.Max(minimum, Math.Min(maximum, value));
    public static int CeilToInt(float value) => (int)Math.Ceiling(value);
    public static int FloorToInt(float value) => (int)Math.Floor(value);
}

internal static class GUI
{
    public static Rect Window(
        int id,
        Rect rect,
        Action<int> draw,
        string title)
    {
        draw(id);
        return rect;
    }

    public static void DrawTextureWithTexCoords(
        Rect position,
        Texture2D texture,
        Rect textureCoordinates,
        bool alphaBlend) { }

    public static void Box(Rect position, string text) { }
    public static void DragWindow(Rect position) { }
}

internal static class GUIUtility
{
    public static int hotControl { get; set; }

    public static int GetControlID(
        int hint,
        FocusType focusType,
        Rect position) => hint;

    public static Vector2 GUIToScreenPoint(Vector2 point) => point;
}

internal enum FocusType
{
    Passive
}

internal enum EventType
{
    MouseDown,
    MouseDrag,
    MouseUp,
    Ignore
}

internal sealed class Event
{
    public static Event current { get; } = new();
    public Vector2 mousePosition { get; set; }
    public int button { get; set; }

    public EventType GetTypeForControl(int controlId) => EventType.Ignore;
    public void Use() { }
}
