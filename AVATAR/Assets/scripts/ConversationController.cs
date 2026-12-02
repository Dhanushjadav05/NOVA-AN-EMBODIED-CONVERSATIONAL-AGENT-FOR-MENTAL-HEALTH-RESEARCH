using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Central coordinator orchestrating the full conversational pipeline:
/// IDLE -> RECORDING (Hold SPACE) -> PROCESSING -> SPEAKING -> IDLE
/// Renders a high-resolution, responsive UI on the right side of the screen.
/// </summary>
public class ConversationController : MonoBehaviour
{
    public enum ConversationState
    {
        Idle,
        Recording,
        Processing,
        Speaking
    }

    [Header("Component References")]
    public MicrophoneRecorder microphoneRecorder;
    public ApiClient apiClient;
    public AudioPlaybackManager audioPlaybackManager;
    public FacialExpressionController facialExpressionController;
    public WebcamManager webcamManager;
    public LipSync lipSync;

    [Header("Input Settings")]
    public KeyCode pushToTalkKey = KeyCode.Space;

    [Header("Session Settings")]
    public string researchParticipantId = "PARTICIPANT_001";
    public bool autoStartSessionOnAwake = true;

    [Header("Runtime State")]
    public ConversationState currentState = ConversationState.Idle;
    public string currentSessionId = "";
    public int currentTurnNumber = 0;
    public string lastUserTranscript = "";
    public string lastAvatarResponse = "";
    public string lastErrorMessage = "";
    public string lastReportUrl = "";
    public bool isSessionEnded = false;
    public bool isEndingSession = false;

    // Multi-message playback queue
    private Queue<ApiClient.NovaMessageData> messageQueue = new Queue<ApiClient.NovaMessageData>();
    private ApiClient.NovaMessageData currentPlayingMessage = null;

    // GUI Styling Cache
    private GUIStyle panelBoxStyle;
    private GUIStyle headerTitleStyle;
    private GUIStyle statusBadgeStyle;
    private GUIStyle responseTextStyle;
    private GUIStyle transcriptTextStyle;
    private GUIStyle topInfoStyle;
    private GUIStyle actionButtonStyle;
    private GUIStyle secondaryButtonStyle;
    private GUIStyle successButtonStyle;
    private Texture2D panelBgTex;
    private Texture2D statusBadgeBgTex;
    private Texture2D btnNormalTex;
    private Texture2D btnHoverTex;
    private Texture2D btnSuccessTex;

    void Awake()
    {
        // Auto-detect components on this GameObject or scene if not assigned
        if (microphoneRecorder == null)
            microphoneRecorder = GetComponent<MicrophoneRecorder>() ?? FindAnyObjectByType<MicrophoneRecorder>();

        if (apiClient == null)
            apiClient = GetComponent<ApiClient>() ?? FindAnyObjectByType<ApiClient>();

        if (audioPlaybackManager == null)
            audioPlaybackManager = GetComponent<AudioPlaybackManager>() ?? FindAnyObjectByType<AudioPlaybackManager>();

        if (facialExpressionController == null)
            facialExpressionController = GetComponent<FacialExpressionController>() ?? FindAnyObjectByType<FacialExpressionController>();

        if (webcamManager == null)
        {
            webcamManager = GetComponent<WebcamManager>() ?? FindAnyObjectByType<WebcamManager>();
            if (webcamManager == null)
            {
                Debug.Log("[ConversationController] WebcamManager component not found on GameObject or Scene. Automatically adding WebcamManager to ConversationManager GameObject.");
                webcamManager = gameObject.AddComponent<WebcamManager>();
            }
            else
            {
                Debug.Log($"[ConversationController] WebcamManager found and bound from GameObject '{webcamManager.gameObject.name}'.");
            }
        }

        if (lipSync == null)
            lipSync = GetComponentInChildren<LipSync>() ?? FindAnyObjectByType<LipSync>();
    }

    void Start()
    {
        // Bind events
        if (microphoneRecorder != null)
        {
            microphoneRecorder.OnRecordingFinished += HandleRecordingFinished;
            microphoneRecorder.OnRecordingError += HandleRecordingError;
        }

        if (audioPlaybackManager != null)
        {
            audioPlaybackManager.OnAudioPlaybackFinished += HandlePlaybackFinished;
            audioPlaybackManager.OnAudioPlaybackError += HandlePlaybackError;
        }

        // Notify dashboard that avatar is loaded and ready
        NovaWebGlBridge.SendEvent("avatar_ready", string.IsNullOrEmpty(currentSessionId) ? "ready" : currentSessionId);

        // In WebGL, default to waiting for dashboard session coordination unless autoStart is forced
        bool shouldAutoStart = autoStartSessionOnAwake;
#if UNITY_WEBGL && !UNITY_EDITOR
        shouldAutoStart = false; // WebGL relies on dashboard coordination or explicit Start Session
#endif

        if (shouldAutoStart && apiClient != null)
        {
            InitializeSession();
        }
    }

    void OnDestroy()
    {
        if (microphoneRecorder != null)
        {
            microphoneRecorder.OnRecordingFinished -= HandleRecordingFinished;
            microphoneRecorder.OnRecordingError -= HandleRecordingError;
        }

        if (audioPlaybackManager != null)
        {
            audioPlaybackManager.OnAudioPlaybackFinished -= HandlePlaybackFinished;
            audioPlaybackManager.OnAudioPlaybackError -= HandlePlaybackError;
        }
    }

    /// <summary>
    /// Initializes session coordination from the external dashboard.
    /// </summary>
    public void InitSessionFromDashboard(string sessionId)
    {
        Debug.Log($"[ConversationController] Initialized session from dashboard: '{sessionId}'");
        if (string.IsNullOrEmpty(sessionId)) return;

        currentSessionId = sessionId;
        isSessionEnded = false;
        isEndingSession = false;
        currentState = ConversationState.Idle;
        lastReportUrl = "";
        lastErrorMessage = "";

#if !UNITY_WEBGL || UNITY_EDITOR
        if (webcamManager != null)
        {
            webcamManager.StartCapture(currentSessionId);
        }
#endif

        NovaWebGlBridge.SendEvent("session_synchronized", currentSessionId);
    }

    /// <summary>
    /// Sets session state requested by dashboard (active, paused, ended, etc.).
    /// </summary>
    public void SetSessionState(string stateName)
    {
        Debug.Log($"[ConversationController] SetSessionState received: '{stateName}'");
        if (string.IsNullOrEmpty(stateName)) return;

        string stateLower = stateName.ToLower().Trim();
        if (stateLower == "paused")
        {
            if (currentState == ConversationState.Recording && microphoneRecorder != null)
            {
                microphoneRecorder.StopRecording();
            }
            currentState = ConversationState.Idle;
        }
        else if (stateLower == "ended")
        {
            if (!isSessionEnded && !isEndingSession)
            {
                EndCurrentSession();
            }
        }
        else if (stateLower == "active")
        {
            isSessionEnded = false;
            currentState = ConversationState.Idle;
        }

        NovaWebGlBridge.SendEvent("session_state_changed", stateLower);
    }

    /// <summary>
    /// Plays an avatar conversational turn response sent from the dashboard.
    /// </summary>
    public void PlayAvatarTurnDirect(string jsonPayload)
    {
        try
        {
            var turnData = Newtonsoft.Json.JsonConvert.DeserializeObject<ApiClient.ChatAudioResponseData>(jsonPayload);
            if (turnData != null)
            {
                HandleTurnResponse(turnData);
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"[ConversationController] Failed to deserialize turn payload: {ex.Message}");
        }
    }

    /// <summary>
    /// Explicitly control avatar lip sync speaking state from dashboard/browser.
    /// 1 = speaking (visemes active), 0 = idle (mouth reset to neutral).
    /// </summary>
    public void SetAvatarSpeaking(int speaking)
    {
        if (lipSync == null)
            lipSync = GetComponentInChildren<LipSync>() ?? FindAnyObjectByType<LipSync>();

        if (lipSync != null)
        {
            lipSync.SetSpeakingState(speaking);
        }
    }

    public void SetAvatarSpeaking(string speaking)
    {
        int val = (!string.IsNullOrEmpty(speaking) && (speaking == "1" || speaking.ToLower() == "true")) ? 1 : 0;
        SetAvatarSpeaking(val);
    }

    public void SetMouthCue(string cue)
    {
        if (lipSync == null)
            lipSync = GetComponentInChildren<LipSync>() ?? FindAnyObjectByType<LipSync>();

        if (lipSync != null)
        {
            lipSync.SetMouthCue(cue);
        }
    }

    public void SetMouthAmount(string amountStr)
    {
        if (lipSync == null)
            lipSync = GetComponentInChildren<LipSync>() ?? FindAnyObjectByType<LipSync>();

        if (lipSync != null)
        {
            lipSync.SetMouthAmount(amountStr);
        }
    }

    public void SetMouthAmount(float amount)
    {
        if (lipSync == null)
            lipSync = GetComponentInChildren<LipSync>() ?? FindAnyObjectByType<LipSync>();

        if (lipSync != null)
        {
            lipSync.SetMouthAmount(amount);
        }
    }

    public void SetMouthOpen(string amountStr) => SetMouthAmount(amountStr);
    public void SetMouthOpen(float amount) => SetMouthAmount(amount);

    public void ResetMouth()
    {
        if (lipSync == null)
            lipSync = GetComponentInChildren<LipSync>() ?? FindAnyObjectByType<LipSync>();

        if (lipSync != null)
        {
            lipSync.ResetMouth();
        }
    }

    /// <summary>
    /// Initializes a research session with the backend.
    /// </summary>
    public void InitializeSession()
    {
        Debug.Log("[ConversationController] Initializing research session with backend...");
        isSessionEnded = false;
        isEndingSession = false;
        lastReportUrl = "";
        lastErrorMessage = "";
        currentTurnNumber = 0;
        lastUserTranscript = "";
        lastAvatarResponse = "";

        apiClient.StartSession(
            researchParticipantId,
            onSuccess: (res) =>
            {
                currentSessionId = res.session_id;
                Debug.Log($"[ConversationController] Session active: {currentSessionId}");
                if (webcamManager != null)
                {
                    webcamManager.StartCapture(currentSessionId);
                }
                NovaWebGlBridge.SendEvent("session_created_from_unity", currentSessionId);
            },
            onError: (err) =>
            {
                Debug.LogWarning($"[ConversationController] Backend connection warning: {err}. Using local session identifier.");
                currentSessionId = $"session_local_{Guid.NewGuid().ToString().Substring(0, 8)}";
                if (webcamManager != null)
                {
                    webcamManager.StartCapture(currentSessionId);
                }
                NovaWebGlBridge.SendEvent("session_created_from_unity", currentSessionId);
            }
        );
    }

    /// <summary>
    /// Finalizes the current research session and requests report generation.
    /// </summary>
    public void EndCurrentSession()
    {
        if (isEndingSession || isSessionEnded || string.IsNullOrEmpty(currentSessionId))
            return;

        StartCoroutine(EndSessionRoutine());
    }

    private IEnumerator EndSessionRoutine()
    {
        Debug.Log($"[ConversationController] Ending session: {currentSessionId}...");
        isEndingSession = true;
        lastErrorMessage = "";

        // Stop camera capture and wait briefly for pending frame uploads
        if (webcamManager != null)
        {
            webcamManager.StopCapture();
            yield return webcamManager.WaitForPendingUploadsRoutine(2.5f);
        }

        apiClient.EndSession(
            currentSessionId,
            onSuccess: (res) =>
            {
                isEndingSession = false;
                isSessionEnded = true;
                
                string fullUrl = res.report_url;
                if (!string.IsNullOrEmpty(fullUrl) && !fullUrl.StartsWith("http", StringComparison.OrdinalIgnoreCase))
                {
                    fullUrl = $"{apiClient.baseUrl.TrimEnd('/')}/{res.report_url.TrimStart('/')}";
                }
                lastReportUrl = fullUrl;
                Debug.Log($"[ConversationController] Session finalized successfully. Report URL: {lastReportUrl}");
            },
            onError: (err) =>
            {
                isEndingSession = false;
                lastErrorMessage = $"Failed to finalize session: {err}";
                Debug.LogError($"[ConversationController] {lastErrorMessage}");
            }
        );
    }

    /// <summary>
    /// Opens the generated HTML session report in the default browser.
    /// </summary>
    public void OpenLastReport()
    {
        if (!string.IsNullOrEmpty(lastReportUrl))
        {
            Debug.Log($"[ConversationController] Opening report URL: {lastReportUrl}");
            Application.OpenURL(lastReportUrl);
        }
    }

    void Update()
    {
        HandleInput();
    }

    private void HandleInput()
    {
        if (isSessionEnded || isEndingSession)
            return;

        // SPACE DOWN -> Start Recording if Idle
        if (Input.GetKeyDown(pushToTalkKey))
        {
            if (currentState == ConversationState.Idle)
            {
                if (string.IsNullOrEmpty(currentSessionId))
                {
                    currentSessionId = $"session_local_{Guid.NewGuid().ToString().Substring(0, 8)}";
                }

                if (microphoneRecorder != null && microphoneRecorder.StartRecording())
                {
                    currentState = ConversationState.Recording;
                    lastErrorMessage = "";
                }
            }
        }

        // SPACE UP -> Stop Recording if Recording
        if (Input.GetKeyUp(pushToTalkKey))
        {
            if (currentState == ConversationState.Recording)
            {
                if (microphoneRecorder != null)
                {
                    microphoneRecorder.StopRecording();
                }
            }
        }
    }

    private void HandleRecordingFinished(byte[] wavBytes, float duration)
    {
        if (wavBytes == null || wavBytes.Length == 0)
        {
            currentState = ConversationState.Idle;
            return;
        }

        currentState = ConversationState.Processing;

        apiClient.SendAudioTurn(
            currentSessionId,
            wavBytes,
            onSuccess: HandleTurnResponse,
            onError: (err) =>
            {
                Debug.LogError($"[ConversationController] Turn processing error: {err}");
                lastErrorMessage = err;
                currentState = ConversationState.Idle;
                if (facialExpressionController != null)
                {
                    facialExpressionController.ResetToNeutral();
                }
            }
        );
    }

    private void HandleRecordingError(string error)
    {
        Debug.LogError($"[ConversationController] Microphone error: {error}");
        lastErrorMessage = error;
        currentState = ConversationState.Idle;
        if (facialExpressionController != null)
        {
            facialExpressionController.ResetToNeutral();
        }
    }

    private void HandleTurnResponse(ApiClient.ChatAudioResponseData turnData)
    {
        if (turnData == null)
        {
            Debug.LogError("[ConversationController] Received null response from backend.");
            currentState = ConversationState.Idle;
            if (facialExpressionController != null)
            {
                facialExpressionController.ResetToNeutral();
            }
            return;
        }

        currentTurnNumber = turnData.turn_number;
        lastUserTranscript = turnData.user_transcript;

        // Clear and populate message queue
        messageQueue.Clear();
        if (turnData.messages != null && turnData.messages.Count > 0)
        {
            foreach (var msg in turnData.messages)
            {
                messageQueue.Enqueue(msg);
            }
        }
        else if (turnData.response != null)
        {
            messageQueue.Enqueue(turnData.response);
        }

        PlayNextMessageInQueue();
    }

    private void PlayNextMessageInQueue()
    {
        if (messageQueue.Count == 0)
        {
            // All messages in turn completed
            currentState = ConversationState.Idle;
            currentPlayingMessage = null;
            if (facialExpressionController != null)
            {
                facialExpressionController.ResetToNeutral();
            }
            return;
        }

        currentPlayingMessage = messageQueue.Dequeue();
        lastAvatarResponse = currentPlayingMessage.text;

        // Apply facial emotion (smile, sad, angry, surprised, concerned, neutral)
        if (facialExpressionController != null)
        {
            facialExpressionController.SetEmotion(currentPlayingMessage.facial_expression);
        }

        // Fetch and apply LipSync JSON cues if provided
        string lipSyncUrl = currentPlayingMessage.lip_sync_url;
        if (!string.IsNullOrEmpty(lipSyncUrl) && lipSync != null)
        {
            if (!lipSyncUrl.StartsWith("http", StringComparison.OrdinalIgnoreCase))
            {
                lipSyncUrl = $"{apiClient.baseUrl.TrimEnd('/')}/{lipSyncUrl.TrimStart('/')}";
            }
            StartCoroutine(DownloadLipSyncRoutine(lipSyncUrl));
        }

        // Format audio URL
        string audioUrl = currentPlayingMessage.audio_url;
        if (!string.IsNullOrEmpty(audioUrl))
        {
            if (!audioUrl.StartsWith("http", StringComparison.OrdinalIgnoreCase))
            {
                audioUrl = $"{apiClient.baseUrl.TrimEnd('/')}/{audioUrl.TrimStart('/')}";
            }

            currentState = ConversationState.Speaking;
            if (lipSync != null)
            {
                lipSync.SetSpeakingState(1);
            }
            audioPlaybackManager.PlayAudioFromUrl(audioUrl, onComplete: HandlePlaybackFinished, onError: HandlePlaybackError);
        }
        else
        {
            // If no audio attached, finish immediately or advance
            HandlePlaybackFinished();
        }
    }

    private IEnumerator DownloadLipSyncRoutine(string url)
    {
        using (UnityEngine.Networking.UnityWebRequest req = UnityEngine.Networking.UnityWebRequest.Get(url))
        {
            yield return req.SendWebRequest();
            if (req.result == UnityEngine.Networking.UnityWebRequest.Result.Success && req.downloadHandler != null)
            {
                if (lipSync != null)
                {
                    lipSync.LoadLipSyncJson(req.downloadHandler.text);
                }
            }
        }
    }

    private void HandlePlaybackFinished()
    {
        if (lipSync != null)
        {
            lipSync.SetSpeakingState(0);
        }

        if (messageQueue.Count > 0)
        {
            PlayNextMessageInQueue();
        }
        else
        {
            Debug.Log("[ConversationController] Speech playback completed. Returning to Idle.");
            currentState = ConversationState.Idle;
            currentPlayingMessage = null;

            if (facialExpressionController != null)
            {
                facialExpressionController.ResetToNeutral();
            }
        }
    }

    private void HandlePlaybackError(string err)
    {
        Debug.LogError($"[ConversationController] Audio playback error: {err}");
        lastErrorMessage = "Audio playback failed.";
        currentState = ConversationState.Idle;

        if (lipSync != null)
        {
            lipSync.SetSpeakingState(0);
        }

        if (facialExpressionController != null)
        {
            facialExpressionController.ResetToNeutral();
        }
    }

    #region GUI Display (Right-Side Scaled Interaction Panel)

    void OnGUI()
    {
#if UNITY_WEBGL && !UNITY_EDITOR
        return; // In WebGL, React ParticipantPortal renders the clean distraction-free UI
#endif
        InitializeGUIStyles();

        // Screen resolution scaling factor (Reference: 1920 x 1080)
        float baseWidth = 1920f;
        float baseHeight = 1080f;
        float scale = Mathf.Min(Screen.width / baseWidth, Screen.height / baseHeight);
        scale = Mathf.Clamp(scale, 0.75f, 2.0f);

        // Save original GUI matrix
        Matrix4x4 origMatrix = GUI.matrix;
        GUI.matrix = Matrix4x4.TRS(Vector3.zero, Quaternion.identity, new Vector3(scale, scale, 1f));

        // Scaled virtual screen dimensions
        float vWidth = Screen.width / scale;
        float vHeight = Screen.height / scale;

        // RIGHT SIDE PANEL: Right = 30, Bottom = 30, Width = 460, Height = 250
        float panelWidth = 460f;
        float panelHeight = 250f;
        float panelX = vWidth - panelWidth - 30f;
        float panelY = vHeight - panelHeight - 30f;

        Rect panelRect = new Rect(panelX, panelY, panelWidth, panelHeight);
        GUI.Box(panelRect, GUIContent.none, panelBoxStyle);

        // Internal Content Area
        GUILayout.BeginArea(new Rect(panelX + 18f, panelY + 14f, panelWidth - 36f, panelHeight - 28f));

        // Top Row: Avatar Name & Status Pill
        GUILayout.BeginHorizontal();
        GUILayout.Label("NOVA", headerTitleStyle);

        GUILayout.FlexibleSpace();

        // Dynamic Status Badge
        string statusLabel = "Hold SPACE to speak";
        Color badgeColor = new Color(0.2f, 0.85f, 0.5f); // Soft emerald green

        if (isSessionEnded)
        {
            statusLabel = "✔ Session Finalized";
            badgeColor = new Color(0.3f, 0.85f, 0.5f);
        }
        else if (isEndingSession)
        {
            statusLabel = "⏳ Finalizing...";
            badgeColor = new Color(1f, 0.8f, 0.2f);
        }
        else
        {
            switch (currentState)
            {
                case ConversationState.Idle:
                    statusLabel = "Hold SPACE to speak";
                    badgeColor = new Color(0.3f, 0.85f, 0.5f);
                    break;
                case ConversationState.Recording:
                    statusLabel = "● Listening...";
                    badgeColor = new Color(1f, 0.35f, 0.35f);
                    break;
                case ConversationState.Processing:
                    statusLabel = "⏳ Thinking...";
                    badgeColor = new Color(1f, 0.8f, 0.2f);
                    break;
                case ConversationState.Speaking:
                    statusLabel = "🔊 Nova is speaking...";
                    badgeColor = new Color(0.3f, 0.75f, 1f);
                    break;
            }
        }

        GUI.color = badgeColor;
        GUILayout.Label(statusLabel, statusBadgeStyle);
        GUI.color = Color.white;
        GUILayout.EndHorizontal();

        GUILayout.Space(6f);

        // Middle Row: Latest Nova Response Text Display
        if (!string.IsNullOrEmpty(lastErrorMessage))
        {
            GUI.color = new Color(1f, 0.4f, 0.4f);
            GUILayout.Label(lastErrorMessage, transcriptTextStyle);
            GUI.color = Color.white;
        }
        else if (!string.IsNullOrEmpty(lastAvatarResponse))
        {
            GUILayout.Label($"\"{lastAvatarResponse}\"", responseTextStyle);
        }
        else
        {
            GUI.color = new Color(0.7f, 0.75f, 0.85f, 0.6f);
            GUILayout.Label(isSessionEnded ? "Session completed. View the multimodal report below." : "Press and hold the SPACE key to talk with Nova.", responseTextStyle);
            GUI.color = Color.white;
        }

        // Optional User Transcript Subtitle
        if (!string.IsNullOrEmpty(lastUserTranscript) && !isSessionEnded)
        {
            GUILayout.Space(4f);
            GUI.color = new Color(0.8f, 0.85f, 0.95f, 0.75f);
            GUILayout.Label($"You: \"{lastUserTranscript}\"", transcriptTextStyle);
            GUI.color = Color.white;
        }

        GUILayout.FlexibleSpace();

        // Bottom Action Controls Row
        GUILayout.BeginHorizontal();

        if (isSessionEnded)
        {
            if (GUILayout.Button("📊 Open Session Report", successButtonStyle, GUILayout.Height(34f)))
            {
                OpenLastReport();
            }

            GUILayout.Space(8f);

            if (GUILayout.Button("➕ New Session", secondaryButtonStyle, GUILayout.Height(34f), GUILayout.Width(130f)))
            {
                InitializeSession();
            }
        }
        else if (isEndingSession)
        {
            GUI.enabled = false;
            GUILayout.Button("⏳ Finalizing Report...", actionButtonStyle, GUILayout.Height(34f));
            GUI.enabled = true;
        }
        else
        {
            if (currentTurnNumber > 0 || currentState == ConversationState.Idle)
            {
                if (GUILayout.Button("⏹ End Session & View Report", actionButtonStyle, GUILayout.Height(32f)))
                {
                    EndCurrentSession();
                }
            }
        }

        GUILayout.EndHorizontal();

        GUILayout.EndArea();

        // Top Left Subtle Session Banner
        GUI.color = new Color(1f, 1f, 1f, 0.6f);
        string info = $"Session: {currentSessionId} | Turn #{currentTurnNumber} | State: {(isSessionEnded ? "Finalized" : currentState.ToString())}";
        GUI.Label(new Rect(20, 20, 600, 25), info, topInfoStyle);
        GUI.color = Color.white;

        // Restore matrix
        GUI.matrix = origMatrix;
    }

    private void InitializeGUIStyles()
    {
        if (panelBgTex == null)
        {
            panelBgTex = new Texture2D(1, 1);
            panelBgTex.SetPixel(0, 0, new Color(0.06f, 0.08f, 0.12f, 0.92f)); // Sleek dark slate
            panelBgTex.Apply();
        }

        if (btnNormalTex == null)
        {
            btnNormalTex = new Texture2D(1, 1);
            btnNormalTex.SetPixel(0, 0, new Color(0.18f, 0.22f, 0.32f, 0.95f));
            btnNormalTex.Apply();
        }

        if (btnHoverTex == null)
        {
            btnHoverTex = new Texture2D(1, 1);
            btnHoverTex.SetPixel(0, 0, new Color(0.25f, 0.32f, 0.48f, 1.0f));
            btnHoverTex.Apply();
        }

        if (btnSuccessTex == null)
        {
            btnSuccessTex = new Texture2D(1, 1);
            btnSuccessTex.SetPixel(0, 0, new Color(0.12f, 0.55f, 0.35f, 0.95f)); // Emerald accent
            btnSuccessTex.Apply();
        }

        if (panelBoxStyle == null)
        {
            panelBoxStyle = new GUIStyle(GUI.skin.box)
            {
                normal = { background = panelBgTex }
            };
        }

        if (headerTitleStyle == null)
        {
            headerTitleStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 24,
                fontStyle = FontStyle.Bold,
                normal = { textColor = new Color(0.95f, 0.97f, 1.0f) }
            };
        }

        if (statusBadgeStyle == null)
        {
            statusBadgeStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 15,
                fontStyle = FontStyle.Bold,
                alignment = TextAnchor.MiddleRight
            };
        }

        if (responseTextStyle == null)
        {
            responseTextStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 18,
                fontStyle = FontStyle.Normal,
                wordWrap = true,
                normal = { textColor = new Color(0.92f, 0.95f, 0.98f) }
            };
        }

        if (transcriptTextStyle == null)
        {
            transcriptTextStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 14,
                fontStyle = FontStyle.Italic,
                wordWrap = true,
                normal = { textColor = new Color(0.75f, 0.8f, 0.9f) }
            };
        }

        if (topInfoStyle == null)
        {
            topInfoStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 14,
                fontStyle = FontStyle.Normal,
                normal = { textColor = new Color(0.8f, 0.85f, 0.9f) }
            };
        }

        if (actionButtonStyle == null)
        {
            actionButtonStyle = new GUIStyle(GUI.skin.button)
            {
                fontSize = 14,
                fontStyle = FontStyle.Bold,
                alignment = TextAnchor.MiddleCenter,
                normal = { background = btnNormalTex, textColor = new Color(0.9f, 0.93f, 0.98f) },
                hover = { background = btnHoverTex, textColor = Color.white }
            };
        }

        if (secondaryButtonStyle == null)
        {
            secondaryButtonStyle = new GUIStyle(GUI.skin.button)
            {
                fontSize = 13,
                fontStyle = FontStyle.Normal,
                alignment = TextAnchor.MiddleCenter,
                normal = { background = btnNormalTex, textColor = new Color(0.8f, 0.85f, 0.92f) },
                hover = { background = btnHoverTex, textColor = Color.white }
            };
        }

        if (successButtonStyle == null)
        {
            successButtonStyle = new GUIStyle(GUI.skin.button)
            {
                fontSize = 15,
                fontStyle = FontStyle.Bold,
                alignment = TextAnchor.MiddleCenter,
                normal = { background = btnSuccessTex, textColor = Color.white },
                hover = { background = btnHoverTex, textColor = Color.white }
            };
        }
    }

    #endregion
}
