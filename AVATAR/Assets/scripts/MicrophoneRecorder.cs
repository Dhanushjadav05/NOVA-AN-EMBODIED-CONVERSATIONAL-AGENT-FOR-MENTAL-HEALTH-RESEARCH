using System;
using System.IO;
using UnityEngine;

/// <summary>
/// Handles push-to-talk microphone recording and encodes audio into standard 16-bit PCM WAV format.
/// </summary>
public class MicrophoneRecorder : MonoBehaviour
{
    [Header("Microphone Settings")]
    [Tooltip("Target recording sample rate in Hz")]
    public int sampleRate = 16000;

    [Tooltip("Maximum allowed recording length in seconds")]
    public int maxRecordingSeconds = 30;

    [Header("Input Configuration")]
    public KeyCode pushToTalkKey = KeyCode.Space;

    public bool isRecording { get; private set; } = false;
    public bool isEnabled { get; set; } = true;

    private string selectedDevice;
    private AudioClip recordingClip;
    private float recordingStartTime;

    public event Action OnRecordingStarted;
    public event Action<byte[], float> OnRecordingFinished; // (wavBytes, durationSeconds)
    public event Action<string> OnRecordingError;

    void Start()
    {
        if (Microphone.devices.Length > 0)
        {
            selectedDevice = Microphone.devices[0];
            Debug.Log($"[MicrophoneRecorder] Initialized with microphone: '{selectedDevice}'");
        }
        else
        {
            Debug.LogWarning("[MicrophoneRecorder] No microphone input devices found on system.");
        }
    }

    /// <summary>
    /// Starts recording user audio from the microphone.
    /// </summary>
    public bool StartRecording()
    {
        if (!isEnabled || isRecording)
            return false;

        if (Microphone.devices.Length == 0)
        {
            OnRecordingError?.Invoke("No microphone devices found.");
            return false;
        }

        if (string.IsNullOrEmpty(selectedDevice))
            selectedDevice = Microphone.devices[0];

        try
        {
            recordingClip = Microphone.Start(selectedDevice, false, maxRecordingSeconds, sampleRate);
            recordingStartTime = Time.realtimeSinceStartup;
            isRecording = true;
            OnRecordingStarted?.Invoke();
            Debug.Log("[VOICE] Recording started");
            return true;
        }
        catch (Exception ex)
        {
            Debug.LogError($"[MicrophoneRecorder] Failed to start microphone: {ex.Message}");
            OnRecordingError?.Invoke(ex.Message);
            return false;
        }
    }

    /// <summary>
    /// Stops recording and encodes the captured audio as WAV bytes.
    /// </summary>
    public void StopRecording()
    {
        if (!isRecording)
            return;

        int lastPosition = Microphone.GetPosition(selectedDevice);
        Microphone.End(selectedDevice);
        isRecording = false;

        float duration = Time.realtimeSinceStartup - recordingStartTime;
        Debug.Log($"[VOICE] Recording stopped (duration: {duration:F2}s, samples: {lastPosition})");

        if (lastPosition <= 0 || recordingClip == null)
        {
            OnRecordingError?.Invoke("No audio samples captured.");
            return;
        }

        // Trim audio clip to recorded length and encode to WAV
        byte[] wavBytes = EncodeWav(recordingClip, lastPosition);
        if (wavBytes != null && wavBytes.Length > 0)
        {
            Debug.Log($"[VOICE] WAV size: {wavBytes.Length} bytes");
            OnRecordingFinished?.Invoke(wavBytes, duration);
        }
        else
        {
            OnRecordingError?.Invoke("Failed to encode WAV audio data.");
        }
    }

    /// <summary>
    /// Encodes an AudioClip segment into a standard 16-bit PCM WAV byte array.
    /// </summary>
    public static byte[] EncodeWav(AudioClip clip, int samplesCount)
    {
        if (clip == null || samplesCount <= 0)
            return null;

        int channels = clip.channels;
        int frequency = clip.frequency;

        float[] rawSamples = new float[samplesCount * channels];
        clip.GetData(rawSamples, 0);

        using (MemoryStream stream = new MemoryStream())
        using (BinaryWriter writer = new BinaryWriter(stream))
        {
            // RIFF Header
            writer.Write(new char[4] { 'R', 'I', 'F', 'F' });
            writer.Write(36 + rawSamples.Length * 2); // Subchunk2Size + 36
            writer.Write(new char[4] { 'W', 'A', 'V', 'E' });

            // FMT subchunk
            writer.Write(new char[4] { 'f', 'm', 't', ' ' });
            writer.Write(16); // Subchunk1Size (16 for PCM)
            writer.Write((short)1); // AudioFormat (1 for PCM)
            writer.Write((short)channels);
            writer.Write(frequency);
            writer.Write(frequency * channels * 2); // ByteRate
            writer.Write((short)(channels * 2)); // BlockAlign
            writer.Write((short)16); // BitsPerSample

            // Data subchunk
            writer.Write(new char[4] { 'd', 'a', 't', 'a' });
            writer.Write(rawSamples.Length * 2);

            // PCM 16-bit samples
            for (int i = 0; i < rawSamples.Length; i++)
            {
                short intSample = (short)Mathf.Clamp(rawSamples[i] * 32767.0f, -32768f, 32767f);
                writer.Write(intSample);
            }

            return stream.ToArray();
        }
    }
}
