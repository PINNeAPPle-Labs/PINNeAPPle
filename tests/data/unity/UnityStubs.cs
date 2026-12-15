// Stand-ins for the Unity / glTFast members the generated importer touches, written from
// the call sites rather than from the Unity documentation. Compiling the exporter's output
// against them proves that output is valid C# -- syntax, names, arities, and the brace
// escaping of the template that produced it. It proves nothing about the real API: an
// importer calling a member Unity does not have would compile here and fail there.
// See tests/test_unity_csharp_compiles.py.
using System;
using System.Threading.Tasks;

namespace UnityEngine
{
    public struct Vector3
    {
        public float x, y, z;
        public Vector3(float x, float y, float z) { this.x = x; this.y = y; this.z = z; }
        public static Vector3 zero => new Vector3();
        public static Vector3 one => new Vector3(1f, 1f, 1f);
        public float magnitude => 0f;
    }
    public struct Color
    {
        public float r, g, b, a;
        public Color(float r, float g, float b, float a = 1f) { this.r = r; this.g = g; this.b = b; this.a = a; }
        public static Color Lerp(Color a, Color b, float t) => a;
        public static Color gray => new Color(0.5f, 0.5f, 0.5f);
        public static Color blue => new Color(0f, 0f, 1f);
        public static Color cyan => new Color(0f, 1f, 1f);
        public static Color green => new Color(0f, 1f, 0f);
        public static Color yellow => new Color(1f, 1f, 0f);
        public static Color red => new Color(1f, 0f, 0f);
        public static Color white => new Color(1f, 1f, 1f);
    }
    public struct Quaternion { public static Quaternion Euler(float x, float y, float z) => new Quaternion(); }
    public struct Bounds
    {
        public Vector3 center, size;
        public Bounds(Vector3 center, Vector3 size) { this.center = center; this.size = size; }
        public void Encapsulate(Bounds b) { }
        public void Encapsulate(Vector3 p) { }
    }
    public class Object { public string name; }
    public class Transform : Object
    {
        public Vector3 position, localScale;
        public Quaternion rotation;
        public void LookAt(Vector3 p) { }
        public T[] GetComponentsInChildren<T>() => new T[0];
    }
    public class Component : Object
    {
        public Transform transform; public GameObject gameObject;
        public T GetComponent<T>() => default;
    }
    public class GameObject : Object
    {
        public GameObject(string name) { }
        public Transform transform;
        public T GetComponent<T>() => default;
        public T[] GetComponentsInChildren<T>() => new T[0];
    }
    public class Mesh : Object
    {
        public Vector3[] vertices;
        public Color[] colors;
        public int vertexCount;
        public Bounds bounds;
    }
    public class Renderer : Component { public Material sharedMaterial; public Bounds bounds; }
    public class MeshRenderer : Renderer { }
    public class MeshFilter : Component { public Mesh sharedMesh; public Mesh mesh; }
    public class Shader : Object { public static Shader Find(string name) => null; }
    public class Material : Object
    {
        public Material(Shader shader) { }
        public Color color;
    }
    public static class Debug
    {
        public static void Log(object m) { }
        public static void LogWarning(object m) { }
        public static void LogError(object m) { }
    }
    public static class Mathf
    {
        public static float Max(float a, float b) => a;
        public static float Max(float a, float b, float c, float d) => a;
        public static float Min(float a, float b) => a;
        public static float Clamp01(float v) => v;
        public static bool IsNaN(float f) => false;
    }
    public static class JsonUtility { public static T FromJson<T>(string json) => default; }
    public class SceneViewInstance
    {
        public Camera camera;
        public void LookAt(Vector3 p, Quaternion q, float size) { }
        public void Repaint() { }
    }
    public class Camera : Component { public float farClipPlane; public float fieldOfView; }
    public static class SceneView
    {
        public static SceneViewInstance lastActiveSceneView;
        public static void RepaintAll() { }
    }
    public static class Selection { public static GameObject activeGameObject; }
}

namespace UnityEditor
{
    [AttributeUsage(AttributeTargets.Method)]
    public class MenuItem : Attribute { public MenuItem(string path) { } }

    public static class AssetDatabase
    {
        public static T LoadAssetAtPath<T>(string path) where T : UnityEngine.Object => null;
        public static void CreateAsset(UnityEngine.Object asset, string path) { }
        public static void SaveAssets() { }
        public static void Refresh() { }
    }
}

namespace GLTFast
{
    public class GltfImport
    {
        public Task<bool> Load(string path) => Task.FromResult(true);
        public Task<bool> InstantiateMainSceneAsync(UnityEngine.Transform parent) => Task.FromResult(true);
    }
}
