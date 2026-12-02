using System;
using System.Runtime.InteropServices;
using UnityEngine;

/// <summary>
/// Bridge for communication between Unity WebGL and the NOVA researcher dashboard.
/// </summary>
public static class NovaWebGlBridge
{
#if UNITY_WEBGL && !UNITY_EDITOR
    [DllImport("__Internal")]
    private static extern void NovaNotifyDashboard(string eventType, string payload);
#endif

    public static void SendEvent(string eventType, string payload = "")
    {
#if UNITY_WEBGL && !UNITY_EDITOR
        try
        {
            NovaNotifyDashboard(eventType, payload);
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[NovaWebGlBridge] WebGL notification error ({eventType}): {ex.Message}");
        }
#else
        Debug.Log($"[NovaWebGlBridge Editor Mock] Event: '{eventType}' | Payload: '{payload}'");
#endif
    }
}
