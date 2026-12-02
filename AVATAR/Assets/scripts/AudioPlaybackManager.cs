using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

/// <summary>
/// Downloads avatar speech audio from the backend and plays it through the existing avatar AudioSource.
/// Standardized on 16-bit PCM WAV format (AudioType.WAV) for reliable Unity FMOD decoding.
/// </summary>
public class AudioPlaybackManager : MonoBehaviour
{
    [Header("Target Audio System")]
    [Tooltip("The existing AudioSource component attached to the Ready Player Me Avatar")]
    public AudioSource avatarAudioSource;

    public bool isPlayingAudio { get; private set; } = false;

    public event Action OnAudioPlaybackStarted;
    public event Action OnAudioPlaybackFinished;
    public event Action<string> OnAudioPlaybackError;

    private Coroutine playbackMonitorCoroutine;

    void Awake()
    {
        if (avatarAudioSource == null)
        {
            avatarAudioSource = GetComponent<AudioSource>();
        }

        if (avatarAudioSource != null)
        {
            avatarAudioSource.playOnAwake = false;
            avatarAudioSource.loop = false;
        }
    }

    /// <summary>
    /// Downloads and plays an audio file from the specified URL.
    /// </summary>
    public void PlayAudioFromUrl(string audioUrl, Action onComplete = null, Action<string> onError = null)
    {
        if (avatarAudioSource == null)
        {
            string err = "[AudioPlaybackManager] Avatar AudioSource is not assigned!";
            Debug.LogError(err);
            onError?.Invoke(err);
            OnAudioPlaybackError?.Invoke(err);
            return;
        }

        StartCoroutine(DownloadAndPlayRoutine(audioUrl, onComplete, onError));
    }

    private IEnumerator DownloadAndPlayRoutine(string audioUrl, Action onComplete, Action<string> onError)
    {
        // Standardize AudioType detection: Default to WAV for reliable Unity FMOD decoding
        AudioType audioType = AudioType.WAV;
        if (audioUrl.EndsWith(".mp3", StringComparison.OrdinalIgnoreCase))
        {
            audioType = AudioType.MPEG;
        }
        else if (audioUrl.EndsWith(".ogg", StringComparison.OrdinalIgnoreCase))
        {
            audioType = AudioType.OGGVORBIS;
        }

        Debug.Log($"[VOICE] Downloading WAV from '{audioUrl}'");

        using (UnityWebRequest req = UnityWebRequestMultimedia.GetAudioClip(audioUrl, audioType))
        {
            yield return req.SendWebRequest();

            string contentType = req.GetResponseHeader("Content-Type") ?? "unknown";
            long responseCode = req.responseCode;
            int byteLength = req.downloadHandler?.data != null ? req.downloadHandler.data.Length : 0;

            if (req.result != UnityWebRequest.Result.Success)
            {
                string errMsg = $"[AudioPlaybackManager] Audio download failed: {req.error} (HTTP {responseCode}, Content-Type: {contentType}, URL: {audioUrl})";
                Debug.LogError(errMsg);
                onError?.Invoke(errMsg);
                OnAudioPlaybackError?.Invoke(errMsg);
                yield break;
            }

            Debug.Log($"[VOICE] HTTP status: {responseCode}");

            AudioClip clip = DownloadHandlerAudioClip.GetContent(req);
            if (clip == null)
            {
                string errMsg = $"[AudioPlaybackManager] Downloaded audio content is null or corrupted. (HTTP {responseCode}, Bytes: {byteLength}, Content-Type: {contentType}, AudioType: {audioType}, URL: {audioUrl})";
                Debug.LogError(errMsg);
                onError?.Invoke(errMsg);
                OnAudioPlaybackError?.Invoke(errMsg);
                yield break;
            }

            // In WebGL and async decoders, wait for audio data to decompress
            while (clip.loadState != AudioDataLoadState.Loaded)
            {
                if (clip.loadState == AudioDataLoadState.Failed)
                {
                    Debug.LogError("[AudioPlaybackManager] Failed to decompress audio clip data.");
                    yield break;
                }
                yield return null;
            }

            Debug.Log($"[VOICE] AudioClip length: {clip.length:F2} seconds (Channels: {clip.channels}, Freq: {clip.frequency}Hz)");

            // Assign and play through the existing avatar AudioSource
            avatarAudioSource.Stop();
            avatarAudioSource.loop = false;
            avatarAudioSource.clip = clip;
            avatarAudioSource.Play();

            isPlayingAudio = true;
            Debug.Log("[VOICE] Playing Nova audio");
            OnAudioPlaybackStarted?.Invoke();

            // Monitor completion
            if (playbackMonitorCoroutine != null)
                StopCoroutine(playbackMonitorCoroutine);

            playbackMonitorCoroutine = StartCoroutine(WaitForPlaybackEnd(clip.length, onComplete));
        }
    }

    private IEnumerator WaitForPlaybackEnd(float expectedDuration, Action onComplete)
    {
        // Wait until AudioSource finishes playing (or expected duration + safety margin)
        float elapsed = 0f;
        while (avatarAudioSource != null && avatarAudioSource.isPlaying && elapsed < expectedDuration + 1.0f)
        {
            elapsed += Time.deltaTime;
            yield return null;
        }

        isPlayingAudio = false;
        Debug.Log("[AudioPlaybackManager] Avatar finished speaking.");
        onComplete?.Invoke();
        OnAudioPlaybackFinished?.Invoke();
    }

    /// <summary>
    /// Stops audio playback immediately.
    /// </summary>
    public void StopAudio()
    {
        if (avatarAudioSource != null && avatarAudioSource.isPlaying)
        {
            avatarAudioSource.Stop();
        }

        if (playbackMonitorCoroutine != null)
        {
            StopCoroutine(playbackMonitorCoroutine);
            playbackMonitorCoroutine = null;
        }

        if (isPlayingAudio)
        {
            isPlayingAudio = false;
            OnAudioPlaybackFinished?.Invoke();
        }
    }
}
