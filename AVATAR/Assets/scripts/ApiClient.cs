using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;
using Newtonsoft.Json;

/// <summary>
/// Communicates with the FastAPI backend via UnityWebRequest and Newtonsoft.Json.
/// Handles structured Nova messages, STT audio upload, and health diagnostics.
/// </summary>
public class ApiClient : MonoBehaviour
{
    [Header("Backend Connection")]
    [Tooltip("Base URL of the FastAPI backend server")]
    public string baseUrl = "http://localhost:8000";

    [Tooltip("Request timeout in seconds")]
    public int timeoutSeconds = 30;

    public void SetBaseUrl(string url)
    {
        if (!string.IsNullOrEmpty(url))
        {
            baseUrl = url.TrimEnd('/');
            Debug.Log($"[ApiClient] Base URL updated: {baseUrl}");
        }
    }

    #region Data Transfer Objects (DTOs)

    [Serializable]
    public class HealthProvidersDetail
    {
        public bool openai;
        public bool elevenlabs;
        public bool future_audio_model;
    }

    [Serializable]
    public class HealthResponseData
    {
        public string status;
        public string version;
        public HealthProvidersDetail providers;
        public string database;
    }

    [Serializable]
    public class SessionResponseData
    {
        public string session_id;
        public string research_id;
        public string created_at;
        public string ended_at;
        public int total_turns;
    }

    [Serializable]
    public class NovaMessageData
    {
        public string text;
        public string facial_expression;
        public string animation;
        public string audio_url;
        public string lip_sync_url;
    }

    [Serializable]
    public class AudioAnalysisData
    {
        public bool stuttering;
        public List<string> fumbles;
        [System.NonSerialized]
        [JsonProperty("speech_rate")]
        public float? speech_rate;
        public string emotion;
        public float confidence;
        public bool available;
        public string note;
    }

    [Serializable]
    public class ChatAudioResponseData
    {
        public string session_id;
        public string turn_id;
        public int turn_number;
        public string user_transcript;
        public AudioAnalysisData audio_analysis;
        public List<NovaMessageData> messages;
        public NovaMessageData response;
        public float processing_time_seconds;
    }

    [Serializable]
    public class TurnDetailData
    {
        public string turn_id;
        public string session_id;
        public int turn_number;
        public string timestamp;
        public string user_transcript;
        public string avatar_text;
        public string facial_expression;
        public string animation;
        public string user_audio_url;
        public string avatar_audio_url;
        public string lip_sync_url;
        public string processing_status;
        public float processing_time_seconds;
    }

    [Serializable]
    public class SessionTurnsResponseData
    {
        public string session_id;
        public string research_id;
        public List<TurnDetailData> turns;
    }

    [Serializable]
    public class SessionEndResponseData
    {
        public string session_id;
        public string research_id;
        public string ended_at;
        public int total_turns;
        public string report_url;
        public string report_file_path;
    }

    #endregion

    /// <summary>
    /// Checks backend health.
    /// </summary>
    public void CheckHealth(Action<HealthResponseData> onSuccess, Action<string> onError)
    {
        StartCoroutine(GetRequestRoutine<HealthResponseData>($"{baseUrl}/health", onSuccess, onError));
    }

    /// <summary>
    /// Starts a new session on the backend.
    /// </summary>
    public void StartSession(string researchId, Action<SessionResponseData> onSuccess, Action<string> onError)
    {
        string url = $"{baseUrl}/session/start";
        var payload = new { research_id = researchId };
        string jsonBody = JsonConvert.SerializeObject(payload);

        StartCoroutine(PostJsonRoutine<SessionResponseData>(url, jsonBody, onSuccess, onError));
    }

    /// <summary>
    /// Finalizes a session on the backend and generates the multimodal report.
    /// </summary>
    public void EndSession(string sessionId, Action<SessionEndResponseData> onSuccess, Action<string> onError)
    {
        string url = $"{baseUrl}/session/end";
        var payload = new { session_id = sessionId };
        string jsonBody = JsonConvert.SerializeObject(payload);

        StartCoroutine(PostJsonRoutine<SessionEndResponseData>(url, jsonBody, onSuccess, onError));
    }

    /// <summary>
    /// Sends user audio WAV bytes for processing and receives avatar speech response.
    /// </summary>
    public void SendAudioTurn(
        string sessionId,
        byte[] wavBytes,
        Action<ChatAudioResponseData> onSuccess,
        Action<string> onError)
    {
        string url = $"{baseUrl}/chat/audio";
        StartCoroutine(PostMultipartAudioRoutine(url, sessionId, wavBytes, onSuccess, onError));
    }

    /// <summary>
    /// Retrieves all conversational turns for a session.
    /// </summary>
    public void GetSessionTurns(string sessionId, Action<SessionTurnsResponseData> onSuccess, Action<string> onError)
    {
        string url = $"{baseUrl}/session/{sessionId}/turns";
        StartCoroutine(GetRequestRoutine<SessionTurnsResponseData>(url, onSuccess, onError));
    }

    #region Coroutine Helpers

    private IEnumerator GetRequestRoutine<T>(string url, Action<T> onSuccess, Action<string> onError)
    {
        using (UnityWebRequest req = UnityWebRequest.Get(url))
        {
            req.timeout = timeoutSeconds;
            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                string errMsg = $"[ApiClient] GET {url} failed: {req.error} ({req.responseCode})";
                Debug.LogError(errMsg);
                onError?.Invoke(errMsg);
            }
            else
            {
                try
                {
                    string json = req.downloadHandler.text;
                    T data = JsonConvert.DeserializeObject<T>(json);
                    onSuccess?.Invoke(data);
                }
                catch (Exception ex)
                {
                    string parseErr = $"[ApiClient] Failed to parse JSON response: {ex.Message}";
                    Debug.LogError(parseErr);
                    onError?.Invoke(parseErr);
                }
            }
        }
    }

    private IEnumerator PostJsonRoutine<T>(string url, string jsonBody, Action<T> onSuccess, Action<string> onError)
    {
        using (UnityWebRequest req = new UnityWebRequest(url, "POST"))
        {
            byte[] bodyRaw = System.Text.Encoding.UTF8.GetBytes(jsonBody);
            req.uploadHandler = new UploadHandlerRaw(bodyRaw);
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");
            req.timeout = timeoutSeconds;

            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                string errMsg = $"[ApiClient] POST {url} failed: {req.error} ({req.responseCode})";
                Debug.LogError(errMsg);
                onError?.Invoke(errMsg);
            }
            else
            {
                try
                {
                    string json = req.downloadHandler.text;
                    T data = JsonConvert.DeserializeObject<T>(json);
                    onSuccess?.Invoke(data);
                }
                catch (Exception ex)
                {
                    string parseErr = $"[ApiClient] Failed to parse JSON response: {ex.Message}";
                    Debug.LogError(parseErr);
                    onError?.Invoke(parseErr);
                }
            }
        }
    }

    private IEnumerator PostMultipartAudioRoutine(
        string url,
        string sessionId,
        byte[] wavBytes,
        Action<ChatAudioResponseData> onSuccess,
        Action<string> onError)
    {
        Debug.Log($"[VOICE] Sending audio to backend (session={sessionId}, size={wavBytes.Length} bytes)");

        List<IMultipartFormSection> formData = new List<IMultipartFormSection>
        {
            new MultipartFormDataSection("session_id", sessionId),
            new MultipartFormFileSection("file", wavBytes, "user_speech.wav", "audio/wav")
        };

        using (UnityWebRequest req = UnityWebRequest.Post(url, formData))
        {
            req.timeout = timeoutSeconds;
            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                string responseBody = req.downloadHandler != null ? req.downloadHandler.text : "";
                string detailMsg = "";
                if (!string.IsNullOrEmpty(responseBody))
                {
                    try
                    {
                        var errObj = JsonConvert.DeserializeObject<Dictionary<string, object>>(responseBody);
                        if (errObj != null && errObj.ContainsKey("detail"))
                        {
                            detailMsg = errObj["detail"].ToString();
                        }
                    }
                    catch { }
                }

                string errMsg = !string.IsNullOrEmpty(detailMsg)
                    ? detailMsg
                    : $"[ApiClient] Audio POST failed: {req.error} (HTTP {req.responseCode}). Response: {responseBody}";

                Debug.LogError($"[ApiClient] Audio POST failed: {errMsg}");
                onError?.Invoke(errMsg);
            }
            else
            {
                try
                {
                    string json = req.downloadHandler.text;
                    ChatAudioResponseData data = JsonConvert.DeserializeObject<ChatAudioResponseData>(json);
                    
                    Debug.Log($"[VOICE] Transcript received: \"{data.user_transcript}\"");
                    if (data.response != null)
                    {
                        Debug.Log($"[VOICE] Nova response received: \"{data.response.text}\" [Expr: {data.response.facial_expression}, Anim: {data.response.animation}]");
                        Debug.Log($"[VOICE] Audio URL: {data.response.audio_url}");
                    }

                    onSuccess?.Invoke(data);
                }
                catch (Exception ex)
                {
                    string parseErr = $"[ApiClient] Failed to parse ChatAudioResponse: {ex.Message}";
                    Debug.LogError(parseErr);
                    onError?.Invoke(parseErr);
                }
            }
        }
    }

    /// <summary>
    /// Uploads a sampled JPEG webcam frame for the active research session.
    /// </summary>
    public void UploadCameraFrame(
        string sessionId,
        byte[] jpegBytes,
        long timestampMs,
        int frameIndex,
        Action onSuccess = null,
        Action<string> onError = null)
    {
        string url = $"{baseUrl.TrimEnd('/')}/session/{sessionId}/camera/frame";
        StartCoroutine(UploadCameraFrameRoutine(url, sessionId, jpegBytes, timestampMs, frameIndex, onSuccess, onError));
    }

    private IEnumerator UploadCameraFrameRoutine(
        string url,
        string sessionId,
        byte[] jpegBytes,
        long timestampMs,
        int frameIndex,
        Action onSuccess,
        Action<string> onError)
    {
        List<IMultipartFormSection> formData = new List<IMultipartFormSection>
        {
            new MultipartFormDataSection("timestamp_ms", timestampMs.ToString()),
            new MultipartFormDataSection("frame_index", frameIndex.ToString()),
            new MultipartFormFileSection("file", jpegBytes, $"frame_{frameIndex}.jpg", "image/jpeg")
        };

        using (UnityWebRequest req = UnityWebRequest.Post(url, formData))
        {
            req.timeout = 10;
            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                onError?.Invoke(req.error);
            }
            else
            {
                onSuccess?.Invoke();
            }
        }
    }

    #endregion
}
