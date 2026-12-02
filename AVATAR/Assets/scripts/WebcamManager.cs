using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Manages live webcam capture, frame sampling, UI preview, and backend transmission
/// for multimodal facial and ocular biomarker research in NOVA.
/// </summary>
public class WebcamManager : MonoBehaviour
{
    public enum CameraStatus
    {
        Uninitialized,
        RequestingPermission,
        Starting,
        Active,
        NoCameraFound,
        PermissionDenied,
        CameraError,
        TimedOut,
        Stopped
    }

    [Header("Capture Settings")]
    [Tooltip("Target capture width in pixels")]
    public int requestedWidth = 640;

    [Tooltip("Target capture height in pixels")]
    public int requestedHeight = 480;

    [Tooltip("Target capture framerate in FPS")]
    public int requestedFPS = 15;

    [Tooltip("Sampling interval in seconds between frame uploads to backend")]
    public float sampleIntervalSeconds = 1.0f;

    [Tooltip("JPEG encoding quality (1-100) for network transmission")]
    [Range(30, 95)]
    public int jpegQuality = 75;

    [Header("Preview Settings")]
    [Tooltip("Show live webcam preview picture-in-picture in the UI")]
    public bool showPreviewGUI = false;

    [Tooltip("Preview position on screen (reference 1920x1080 coords)")]
    public Vector2 previewPosition = new Vector2(24, 52);

    [Tooltip("Preview window dimensions")]
    public Vector2 previewSize = new Vector2(240, 180);

    [Header("Optional UI References")]
    [Tooltip("Optional RawImage in Canvas for camera display")]
    public RawImage previewRawImage;

    [Tooltip("Optional UI Text in Canvas for camera status")]
    public Text previewStatusText;

    [Header("Runtime State")]
    public CameraStatus currentStatus = CameraStatus.Uninitialized;
    public string selectedDeviceName = "None";
    public int actualWidth = 0;
    public int actualHeight = 0;
    public int totalFramesSampled = 0;
    public int totalFramesUploaded = 0;
    public int pendingUploads = 0;
    public string lastErrorMessage = "";

    // Private references & buffers
    private WebCamTexture webCamTexture;
    private Texture2D captureTexture;
    private ApiClient apiClient;
    private string activeSessionId = "";
    private bool isCapturing = false;
    private float nextSampleTime = 0f;
    private int frameCounter = 0;
    private Coroutine initCoroutine;

    // GUI Style Cache
    private GUIStyle previewBoxStyle;
    private GUIStyle headerTitleStyle;
    private GUIStyle labelStyle;
    private GUIStyle badgeStyle;
    private GUIStyle viewportBoxStyle;
    private Texture2D boxBgTex;
    private Texture2D viewportBgTex;

    void Awake()
    {
        showPreviewGUI = false;
        Debug.Log($"[WebcamManager] [AWAKE] Initializing on GameObject '{gameObject.name}'.");
        apiClient = GetComponent<ApiClient>() ?? FindAnyObjectByType<ApiClient>();
        if (apiClient == null)
        {
            Debug.LogWarning("[WebcamManager] [AWAKE] ApiClient not found in GameObject or Scene. Frame uploading will be disabled until ApiClient is available.");
        }
        else
        {
            Debug.Log($"[WebcamManager] [AWAKE] ApiClient bound successfully (Target Base URL: {apiClient.baseUrl}).");
        }
    }

    void OnEnable()
    {
        showPreviewGUI = false;
        Debug.Log($"[WebcamManager] [ON_ENABLE] Enabled on '{gameObject.name}'. Current status: {currentStatus}");
    }

    void Start()
    {
#if UNITY_WEBGL && !UNITY_EDITOR
        showPreviewGUI = false;
        Debug.Log("[WebcamManager] [START] WebGL target detected. Browser owns camera feed via HTML5 getUserMedia. Internal camera preview disabled.");
        return;
#else
        Debug.Log("[WebcamManager] [START] Starting camera initialization pipeline.");
        InitializeCamera();
#endif
    }

    /// <summary>
    /// Checks permissions and enumerates available camera devices.
    /// </summary>
    public void InitializeCamera()
    {
        if (initCoroutine != null)
        {
            StopCoroutine(initCoroutine);
        }
        initCoroutine = StartCoroutine(InitCameraRoutine());
    }

    private IEnumerator InitCameraRoutine()
    {
        currentStatus = CameraStatus.RequestingPermission;
        lastErrorMessage = "";
        Debug.Log("[WebcamManager] [INIT] Step 1: Checking WebCam user authorization...");

        // 1. Check and request WebCam authorization
        bool hasAuth = Application.HasUserAuthorization(UserAuthorization.WebCam);
        Debug.Log($"[WebcamManager] [PERMISSIONS] Initial HasUserAuthorization(WebCam) = {hasAuth}");

        if (!hasAuth)
        {
            Debug.Log("[WebcamManager] [PERMISSIONS] Requesting UserAuthorization for WebCam...");
            yield return Application.RequestUserAuthorization(UserAuthorization.WebCam);
            hasAuth = Application.HasUserAuthorization(UserAuthorization.WebCam);
            Debug.Log($"[WebcamManager] [PERMISSIONS] Post-request HasUserAuthorization(WebCam) = {hasAuth}");
        }

        if (!hasAuth)
        {
            currentStatus = CameraStatus.PermissionDenied;
            lastErrorMessage = "Webcam permission denied by user or operating system policy.";
            Debug.LogError($"[WebcamManager] [PERMISSION DENIED] {lastErrorMessage}");
            UpdateOptionalUI();
            yield break;
        }

        // 2. Query available devices (with retry in case devices take a moment to enumerate)
        Debug.Log("[WebcamManager] [INIT] Step 2: Querying WebCamTexture.devices...");
        WebCamDevice[] devices = WebCamTexture.devices;

        int retryCount = 0;
        while ((devices == null || devices.Length == 0) && retryCount < 3)
        {
            retryCount++;
            Debug.Log($"[WebcamManager] [DEVICES] No devices detected yet. Retrying device enumeration (Attempt {retryCount}/3)...");
            yield return new WaitForSeconds(0.4f);
            devices = WebCamTexture.devices;
        }

        if (devices == null || devices.Length == 0)
        {
            currentStatus = CameraStatus.NoCameraFound;
            lastErrorMessage = "No video capture devices found on system.";
            selectedDeviceName = "None";
            Debug.LogError($"[WebcamManager] [NO CAMERA FOUND] {lastErrorMessage}");
            UpdateOptionalUI();
            yield break;
        }

        Debug.Log($"[WebcamManager] [DEVICES FOUND] Discovered {devices.Length} video capture device(s):");
        for (int i = 0; i < devices.Length; i++)
        {
            Debug.Log($"[WebcamManager]   --> Device [{i}]: Name=\"{devices[i].name}\", FrontFacing={devices[i].isFrontFacing}, Kind={devices[i].kind}");
        }

        // 3. Select capture device (prefer front-facing or default to device 0)
        selectedDeviceName = devices[0].name;
        for (int i = 0; i < devices.Length; i++)
        {
            if (devices[i].isFrontFacing)
            {
                selectedDeviceName = devices[i].name;
                break;
            }
        }
        Debug.Log($"[WebcamManager] [DEVICE SELECTED] Selected device: \"{selectedDeviceName}\"");

        // 4. Instantiate WebCamTexture and start stream
        Debug.Log($"[WebcamManager] [INIT] Step 3: Instantiating WebCamTexture for \"{selectedDeviceName}\" ({requestedWidth}x{requestedHeight} @ {requestedFPS} FPS)...");
        currentStatus = CameraStatus.Starting;

        // Clean up previous texture if any
        if (webCamTexture != null)
        {
            try
            {
                if (webCamTexture.isPlaying) webCamTexture.Stop();
                Destroy(webCamTexture);
            }
            catch { }
            webCamTexture = null;
        }

        try
        {
            webCamTexture = new WebCamTexture(selectedDeviceName, requestedWidth, requestedHeight, requestedFPS);
            webCamTexture.Play();
            Debug.Log($"[WebcamManager] [PLAY] WebCamTexture.Play() invoked successfully. isPlaying: {webCamTexture.isPlaying}");
        }
        catch (Exception ex)
        {
            currentStatus = CameraStatus.CameraError;
            lastErrorMessage = $"Failed to start WebCamTexture: {ex.Message}";
            Debug.LogError($"[WebcamManager] [CAMERA ERROR] {lastErrorMessage}\n{ex.StackTrace}");
            UpdateOptionalUI();
            yield break;
        }

        // 5. Wait for initial valid frames from camera
        Debug.Log("[WebcamManager] [INIT] Step 4: Waiting for camera stream warmup & valid frame dimensions...");
        float timeout = Time.realtimeSinceStartup + 10.0f;
        float nextLogTime = Time.realtimeSinceStartup + 1.0f;

        while (Time.realtimeSinceStartup < timeout)
        {
            if (webCamTexture != null && webCamTexture.isPlaying && webCamTexture.width > 16)
            {
                break;
            }

            if (Time.realtimeSinceStartup >= nextLogTime)
            {
                int curW = webCamTexture != null ? webCamTexture.width : -1;
                int curH = webCamTexture != null ? webCamTexture.height : -1;
                bool isPlaying = webCamTexture != null && webCamTexture.isPlaying;
                bool didUpdate = webCamTexture != null && webCamTexture.didUpdateThisFrame;
                Debug.Log($"[WebcamManager] [WARMUP] Waiting for valid frames... isPlaying={isPlaying}, dims=({curW}x{curH}), didUpdate={didUpdate}");
                nextLogTime = Time.realtimeSinceStartup + 1.5f;
            }

            yield return null;
        }

        // 6. Verify frame stream
        if (webCamTexture != null && webCamTexture.isPlaying && webCamTexture.width > 16)
        {
            actualWidth = webCamTexture.width;
            actualHeight = webCamTexture.height;
            currentStatus = CameraStatus.Active;
            captureTexture = new Texture2D(actualWidth, actualHeight, TextureFormat.RGB24, false);
            Debug.Log($"[WebcamManager] [ACTIVE] Live camera feed confirmed: \"{selectedDeviceName}\" ({actualWidth}x{actualHeight} @ {webCamTexture.requestedFPS} FPS, isPlaying={webCamTexture.isPlaying})");
        }
        else
        {
            currentStatus = CameraStatus.TimedOut;
            int curW = webCamTexture != null ? webCamTexture.width : -1;
            int curH = webCamTexture != null ? webCamTexture.height : -1;
            lastErrorMessage = $"Camera started but no frame data arrived within 10s timeout (isPlaying={webCamTexture?.isPlaying}, dims={curW}x{curH}).";
            Debug.LogWarning($"[WebcamManager] [TIMED OUT] {lastErrorMessage}");
        }

        UpdateOptionalUI();
        initCoroutine = null;
    }

    /// <summary>
    /// Begins sampling frames for the designated active research session.
    /// </summary>
    public void StartCapture(string sessionId)
    {
        activeSessionId = sessionId;
        isCapturing = true;
        totalFramesSampled = 0;
        totalFramesUploaded = 0;
        frameCounter = 0;
        nextSampleTime = Time.time;
        Debug.Log($"[WebcamManager] [SESSION CAPTURE] Started frame capture for session: {activeSessionId}");

        if (currentStatus != CameraStatus.Active && (webCamTexture == null || !webCamTexture.isPlaying))
        {
            Debug.Log("[WebcamManager] [SESSION CAPTURE] Camera not active yet. Triggering initialization.");
            InitializeCamera();
        }
    }

    /// <summary>
    /// Stops session frame sampling.
    /// </summary>
    public void StopCapture()
    {
        isCapturing = false;
        Debug.Log($"[WebcamManager] [SESSION CAPTURE] Stopped capture. Total frames sampled: {totalFramesSampled}, uploaded: {totalFramesUploaded}, pending: {pendingUploads}");
    }

    void Update()
    {
        if (webCamTexture == null || !webCamTexture.isPlaying)
            return;

        // Auto-recover to Active if frames begin arriving after initial delay or timeout
        if (webCamTexture.width > 16 && (currentStatus == CameraStatus.Starting || currentStatus == CameraStatus.TimedOut))
        {
            actualWidth = webCamTexture.width;
            actualHeight = webCamTexture.height;
            currentStatus = CameraStatus.Active;
            if (captureTexture == null || captureTexture.width != actualWidth || captureTexture.height != actualHeight)
            {
                captureTexture = new Texture2D(actualWidth, actualHeight, TextureFormat.RGB24, false);
            }
            Debug.Log($"[WebcamManager] [ACTIVE RECOVERED] Valid frames received: \"{selectedDeviceName}\" ({actualWidth}x{actualHeight})");
            UpdateOptionalUI();
        }

        // Periodic frame sampling during active session
        if (isCapturing && !string.IsNullOrEmpty(activeSessionId) && Time.time >= nextSampleTime)
        {
            SampleAndUploadFrame();
            nextSampleTime = Time.time + sampleIntervalSeconds;
        }
    }

    private void SampleAndUploadFrame()
    {
        if (webCamTexture == null || !webCamTexture.isPlaying || webCamTexture.width <= 16)
            return;

        try
        {
            frameCounter++;
            totalFramesSampled++;
            long timestampMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

            if (captureTexture == null || captureTexture.width != webCamTexture.width || captureTexture.height != webCamTexture.height)
            {
                captureTexture = new Texture2D(webCamTexture.width, webCamTexture.height, TextureFormat.RGB24, false);
            }

            // Copy pixels from WebCamTexture to Texture2D
            captureTexture.SetPixels(webCamTexture.GetPixels());
            captureTexture.Apply();

            // Encode to JPEG
            byte[] jpegBytes = captureTexture.EncodeToJPG(jpegQuality);

            if (jpegBytes != null && jpegBytes.Length > 0)
            {
                if (frameCounter == 1)
                {
                    Debug.Log($"[WebcamManager] [FRAME SAMPLE] First frame sampled ({jpegBytes.Length} bytes). Transmitting to backend session: {activeSessionId}...");
                }

                if (apiClient != null)
                {
                    pendingUploads++;
                    int frameIdx = frameCounter;
                    apiClient.UploadCameraFrame(
                        activeSessionId,
                        jpegBytes,
                        timestampMs,
                        frameIdx,
                        onSuccess: () =>
                        {
                            pendingUploads = Mathf.Max(0, pendingUploads - 1);
                            totalFramesUploaded++;
                            if (frameIdx == 1)
                            {
                                Debug.Log($"[WebcamManager] [FRAME UPLOADED] Frame #1 successfully ingested by backend.");
                            }
                        },
                        onError: (err) =>
                        {
                            pendingUploads = Mathf.Max(0, pendingUploads - 1);
                            Debug.LogWarning($"[WebcamManager] [UPLOAD WARNING] Frame #{frameIdx} upload warning: {err}");
                        }
                    );
                }
            }
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[WebcamManager] [SAMPLE EXCEPTION] Frame sampling exception: {ex.Message}");
        }
    }

    private void UpdateOptionalUI()
    {
        if (previewRawImage != null && webCamTexture != null)
        {
            previewRawImage.texture = webCamTexture;
        }

        if (previewStatusText != null)
        {
            previewStatusText.text = $"Camera: {currentStatus}";
        }
    }

    /// <summary>
    /// Flushes pending uploads before finalizing session.
    /// </summary>
    public IEnumerator WaitForPendingUploadsRoutine(float maxTimeoutSeconds = 3.0f)
    {
        Debug.Log($"[WebcamManager] Flushing pending uploads (Pending: {pendingUploads})...");
        float expireTime = Time.realtimeSinceStartup + maxTimeoutSeconds;
        while (pendingUploads > 0 && Time.realtimeSinceStartup < expireTime)
        {
            yield return new WaitForSeconds(0.1f);
        }
        Debug.Log($"[WebcamManager] Upload flush complete. Remaining pending: {pendingUploads}, total uploaded: {totalFramesUploaded}");
    }

    public WebCamTexture GetWebCamTexture()
    {
        return webCamTexture;
    }

    #region GUI Display (Top-Left Scaled Preview Box)

    void OnGUI()
    {
#if UNITY_WEBGL && !UNITY_EDITOR
        return;
#endif
        if (!showPreviewGUI)
            return;

        InitGUIStyles();

        // Ensure OnGUI draws on top of scene elements
        GUI.depth = -10;

        // Resolution scaling factor (Reference: 1920 x 1080)
        float baseWidth = 1920f;
        float baseHeight = 1080f;
        float scale = Mathf.Min(Screen.width / baseWidth, Screen.height / baseHeight);
        scale = Mathf.Clamp(scale, 0.75f, 2.0f);

        // Save original GUI matrix
        Matrix4x4 origMatrix = GUI.matrix;
        GUI.matrix = Matrix4x4.TRS(Vector3.zero, Quaternion.identity, new Vector3(scale, scale, 1f));

        // Render Live Camera Box in top-left corner
        Rect previewRect = new Rect(previewPosition.x, previewPosition.y, previewSize.x, previewSize.y);
        GUI.Box(previewRect, GUIContent.none, previewBoxStyle);

        // Header: Title & Status Badge
        Rect headerTitleRect = new Rect(previewRect.x + 10, previewRect.y + 6, 120, 18);
        GUI.Label(headerTitleRect, "● WEBCAM FEED", headerTitleStyle);

        string badgeText = FormatStatusBadge(currentStatus);
        Color badgeColor = GetStatusColor(currentStatus);

        Rect badgeRect = new Rect(previewRect.x + previewRect.width - 90, previewRect.y + 6, 80, 18);
        GUI.color = badgeColor;
        GUI.Label(badgeRect, badgeText, badgeStyle);
        GUI.color = Color.white;

        // Viewport: Render actual video texture or clear placeholder
        Rect texRect = new Rect(previewRect.x + 10, previewRect.y + 26, previewRect.width - 20, previewRect.height - 52);
        GUI.Box(texRect, GUIContent.none, viewportBoxStyle);

        if (currentStatus == CameraStatus.Active && webCamTexture != null && webCamTexture.isPlaying && webCamTexture.width > 16)
        {
            GUI.DrawTexture(texRect, webCamTexture, ScaleMode.ScaleToFit);
        }
        else
        {
            string placeholderMsg = GetPlaceholderMessage(currentStatus);
            GUI.color = new Color(0.75f, 0.8f, 0.9f, 0.8f);
            GUI.Label(new Rect(texRect.x + 8, texRect.y + (texRect.height / 2) - 12, texRect.width - 16, 24), placeholderMsg, labelStyle);
            GUI.color = Color.white;
        }

        // Footer: Device Name & Frame Stats
        string shortDevName = selectedDeviceName.Length > 20 ? selectedDeviceName.Substring(0, 18) + ".." : selectedDeviceName;
        string statsText = currentStatus == CameraStatus.Active
            ? $"{shortDevName} ({actualWidth}x{actualHeight}) | Sampled: {totalFramesSampled}"
            : $"{shortDevName} | Status: {currentStatus}";

        Rect statsRect = new Rect(previewRect.x + 10, previewRect.y + previewRect.height - 22, previewRect.width - 20, 18);
        GUI.Label(statsRect, statsText, labelStyle);

        // Restore matrix
        GUI.matrix = origMatrix;
    }

    private string FormatStatusBadge(CameraStatus status)
    {
        switch (status)
        {
            case CameraStatus.Active: return "ACTIVE";
            case CameraStatus.Starting: return "STARTING";
            case CameraStatus.RequestingPermission: return "AUTH REQ";
            case CameraStatus.TimedOut: return "TIMED OUT";
            case CameraStatus.NoCameraFound: return "NO CAMERA";
            case CameraStatus.PermissionDenied: return "DENIED";
            case CameraStatus.CameraError: return "ERROR";
            case CameraStatus.Stopped: return "STOPPED";
            default: return "STANDBY";
        }
    }

    private Color GetStatusColor(CameraStatus status)
    {
        switch (status)
        {
            case CameraStatus.Active: return new Color(0.2f, 0.85f, 0.4f); // Emerald Green
            case CameraStatus.Starting:
            case CameraStatus.RequestingPermission: return new Color(1.0f, 0.84f, 0.04f); // Amber / Yellow
            case CameraStatus.TimedOut: return new Color(1.0f, 0.6f, 0.1f); // Orange
            case CameraStatus.NoCameraFound:
            case CameraStatus.PermissionDenied:
            case CameraStatus.CameraError: return new Color(1.0f, 0.3f, 0.3f); // Red
            default: return new Color(0.6f, 0.65f, 0.7f); // Slate
        }
    }

    private string GetPlaceholderMessage(CameraStatus status)
    {
        switch (status)
        {
            case CameraStatus.RequestingPermission: return "Requesting camera permissions...";
            case CameraStatus.Starting: return "Starting video capture device...";
            case CameraStatus.TimedOut: return "Waiting for video frame data...";
            case CameraStatus.NoCameraFound: return "No video capture device detected.";
            case CameraStatus.PermissionDenied: return "Webcam permission denied.";
            case CameraStatus.CameraError: return $"Camera error: {lastErrorMessage}";
            case CameraStatus.Stopped: return "Webcam capture stopped.";
            default: return "Initializing webcam feed...";
        }
    }

    private void InitGUIStyles()
    {
        if (previewBoxStyle != null)
            return;

        boxBgTex = MakeSolidTex(2, 2, new Color(0.06f, 0.08f, 0.12f, 0.92f));
        viewportBgTex = MakeSolidTex(2, 2, new Color(0.02f, 0.03f, 0.05f, 0.95f));

        previewBoxStyle = new GUIStyle(GUI.skin.box)
        {
            normal = { background = boxBgTex },
            border = new RectOffset(4, 4, 4, 4)
        };

        viewportBoxStyle = new GUIStyle(GUI.skin.box)
        {
            normal = { background = viewportBgTex }
        };

        headerTitleStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 12,
            fontStyle = FontStyle.Bold,
            normal = { textColor = new Color(0.3f, 0.75f, 1f) }, // Cyan accent
            alignment = TextAnchor.MiddleLeft
        };

        labelStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 11,
            normal = { textColor = new Color(0.85f, 0.88f, 0.92f) },
            alignment = TextAnchor.MiddleLeft,
            wordWrap = true
        };

        badgeStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleRight
        };
    }

    private Texture2D MakeSolidTex(int width, int height, Color col)
    {
        Color[] pix = new Color[width * height];
        for (int i = 0; i < pix.Length; i++) pix[i] = col;
        Texture2D result = new Texture2D(width, height);
        result.SetPixels(pix);
        result.Apply();
        return result;
    }

    #endregion

    void OnDestroy()
    {
        ReleaseCamera();
    }

    void OnApplicationQuit()
    {
        ReleaseCamera();
    }

    private void ReleaseCamera()
    {
        if (webCamTexture != null)
        {
            try
            {
                if (webCamTexture.isPlaying)
                {
                    webCamTexture.Stop();
                }
                Destroy(webCamTexture);
            }
            catch { }
            webCamTexture = null;
        }

        if (captureTexture != null)
        {
            try
            {
                Destroy(captureTexture);
            }
            catch { }
            captureTexture = null;
        }
        currentStatus = CameraStatus.Stopped;
        Debug.Log("[WebcamManager] Released camera and destroyed textures.");
    }
}
