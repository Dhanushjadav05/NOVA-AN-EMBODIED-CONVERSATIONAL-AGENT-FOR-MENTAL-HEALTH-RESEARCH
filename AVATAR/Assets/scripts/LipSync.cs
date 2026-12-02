using UnityEngine;

/// <summary>
/// Simple, robust lip-sync and jaw controller for Ready Player Me avatar.
/// Directly drives jawOpen, mouthOpen, and viseme_aa blend shapes.
/// Runs in LateUpdate to guarantee Animator never overrides jaw position.
/// </summary>
public class LipSync : MonoBehaviour
{
    [Header("Avatar & Audio")]
    public AudioSource audioSource;
    public SkinnedMeshRenderer faceMesh;

    [Header("Mouth & Jaw Limits (0-100)")]
    public float maxJawOpen = 75f;
    public float maxMouthOpen = 85f;
    public float maxVisemeAa = 90f;

    [Header("Smoothing")]
    public float openSpeed = 30f;
    public float closeSpeed = 20f;

    // BlendShape indices on Wolf3D_Avatar
    private int idx_jawOpen = -1;
    private int idx_mouthOpen = -1;
    private int idx_visemeAa = -1;
    private int idx_visemeO = -1;
    private int idx_visemeE = -1;

    // Current & Target normalized opening (0.0 to 1.0)
    private float targetOpenAmount = 0f;
    private float currentOpenAmount = 0f;
    private bool isSpeaking = false;
    private float speechTimer = 0f;

    void Awake()
    {
        FindComponents();
    }

    void Start()
    {
        FindComponents();
        InitBlendShapes();
    }

    private void FindComponents()
    {
        if (faceMesh == null)
        {
            var smrs = GetComponentsInChildren<SkinnedMeshRenderer>();
            foreach (var smr in smrs)
            {
                if (smr.sharedMesh != null && smr.sharedMesh.GetBlendShapeIndex("jawOpen") >= 0)
                {
                    faceMesh = smr;
                    break;
                }
            }
            if (faceMesh == null && smrs.Length > 0) faceMesh = smrs[0];
        }

        if (audioSource == null)
        {
            audioSource = GetComponent<AudioSource>() ?? GetComponentInChildren<AudioSource>();
        }
    }

    private void InitBlendShapes()
    {
        if (faceMesh == null || faceMesh.sharedMesh == null) return;

        Mesh m = faceMesh.sharedMesh;
        idx_jawOpen = m.GetBlendShapeIndex("jawOpen");
        idx_mouthOpen = m.GetBlendShapeIndex("mouthOpen");
        idx_visemeAa = m.GetBlendShapeIndex("viseme_aa");
        idx_visemeO = m.GetBlendShapeIndex("viseme_O");
        idx_visemeE = m.GetBlendShapeIndex("viseme_E");

        Debug.Log($"[LipSync] Initialized: jawOpen={idx_jawOpen}, mouthOpen={idx_mouthOpen}, viseme_aa={idx_visemeAa}");
    }

    // LateUpdate runs AFTER the Animator evaluates, ensuring the Animator never resets jaw or mouth values!
    void LateUpdate()
    {
        if (faceMesh == null) return;

        // 1. If native AudioSource is playing, measure amplitude
        if (audioSource != null && audioSource.isPlaying)
        {
            float vol = GetNativeAudioVolume();
            if (vol > 0.001f)
            {
                targetOpenAmount = Mathf.Clamp01(vol * 20f);
            }
            else
            {
                // WebGL AudioSource fallback: organic syllable rhythm
                speechTimer += Time.deltaTime * 16f;
                float syllable = Mathf.Abs(Mathf.Sin(speechTimer));
                float harmonic = 0.5f + 0.5f * Mathf.Sin(speechTimer * 0.45f);
                targetOpenAmount = syllable * harmonic * 0.85f;
            }
        }
        else if (isSpeaking && targetOpenAmount <= 0.01f)
        {
            // If browser signaled speaking but no explicit amount was sent
            speechTimer += Time.deltaTime * 16f;
            float syllable = Mathf.Abs(Mathf.Sin(speechTimer));
            float harmonic = 0.5f + 0.5f * Mathf.Sin(speechTimer * 0.45f);
            targetOpenAmount = syllable * harmonic * 0.85f;
        }

        // 2. Smoothly interpolate current opening amount
        float speed = (targetOpenAmount > currentOpenAmount) ? openSpeed : closeSpeed;
        currentOpenAmount = Mathf.Lerp(currentOpenAmount, targetOpenAmount, Time.deltaTime * speed);

        // 3. Apply to actual Ready Player Me mesh
        if (currentOpenAmount > 0.005f)
        {
            float jawWeight = currentOpenAmount * maxJawOpen;
            float mouthWeight = currentOpenAmount * maxMouthOpen;
            float aaWeight = currentOpenAmount * maxVisemeAa;

            if (idx_jawOpen >= 0) faceMesh.SetBlendShapeWeight(idx_jawOpen, jawWeight);
            if (idx_mouthOpen >= 0) faceMesh.SetBlendShapeWeight(idx_mouthOpen, mouthWeight);
            if (idx_visemeAa >= 0) faceMesh.SetBlendShapeWeight(idx_visemeAa, aaWeight);
        }
        else if (currentOpenAmount <= 0.005f && targetOpenAmount == 0f)
        {
            currentOpenAmount = 0f;
            ResetMouthImmediate();
        }
    }

    private float GetNativeAudioVolume()
    {
        if (audioSource == null) return 0f;
        float[] samples = new float[128];
        try
        {
            audioSource.GetOutputData(samples, 0);
            float sum = 0f;
            for (int i = 0; i < samples.Length; i++)
            {
                sum += Mathf.Abs(samples[i]);
            }
            return sum / samples.Length;
        }
        catch
        {
            return 0f;
        }
    }

    // ==========================================
    // Public API for Browser postMessage & SendMessage
    // ==========================================

    /// <summary>
    /// Sets normalized mouth opening (0.0 to 1.0) directly from browser audio amplitude.
    /// </summary>
    public void SetMouthAmount(float amount)
    {
        targetOpenAmount = Mathf.Clamp01(amount);
        isSpeaking = (targetOpenAmount > 0.01f);
    }

    public void SetMouthAmount(string amountStr)
    {
        if (float.TryParse(amountStr, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float val))
        {
            SetMouthAmount(val);
        }
    }

    public void SetMouthOpen(float amount) => SetMouthAmount(amount);
    public void SetMouthOpen(string amountStr) => SetMouthAmount(amountStr);

    /// <summary>
    /// Controls speaking state (1 = active, 0 = idle).
    /// </summary>
    public void SetSpeakingState(int speaking)
    {
        isSpeaking = (speaking != 0);
        if (!isSpeaking)
        {
            targetOpenAmount = 0f;
        }
    }

    public void SetSpeakingState(string speaking)
    {
        int val = (!string.IsNullOrEmpty(speaking) && (speaking == "1" || speaking.ToLower() == "true")) ? 1 : 0;
        SetSpeakingState(val);
    }

    /// <summary>
    /// Cue compatibility: D = wide open, C/E = mid open, B = small, X = closed.
    /// </summary>
    public void SetMouthCue(string cue)
    {
        if (string.IsNullOrEmpty(cue) || cue == "X")
        {
            targetOpenAmount = 0f;
            isSpeaking = false;
        }
        else if (cue == "D")
        {
            targetOpenAmount = 0.95f;
            isSpeaking = true;
        }
        else if (cue == "C" || cue == "E" || cue == "O")
        {
            targetOpenAmount = 0.65f;
            isSpeaking = true;
        }
        else
        {
            targetOpenAmount = 0.35f;
            isSpeaking = true;
        }
    }

    public void LoadLipSyncJson(string jsonText)
    {
        // Handled cleanly via direct real-time audio amplitude / cue streaming
    }

    public void ResetMouth()
    {
        isSpeaking = false;
        targetOpenAmount = 0f;
    }

    public void ResetMouthImmediate()
    {
        isSpeaking = false;
        targetOpenAmount = 0f;
        currentOpenAmount = 0f;
        if (faceMesh != null)
        {
            if (idx_jawOpen >= 0) faceMesh.SetBlendShapeWeight(idx_jawOpen, 0f);
            if (idx_mouthOpen >= 0) faceMesh.SetBlendShapeWeight(idx_mouthOpen, 0f);
            if (idx_visemeAa >= 0) faceMesh.SetBlendShapeWeight(idx_visemeAa, 0f);
            if (idx_visemeO >= 0) faceMesh.SetBlendShapeWeight(idx_visemeO, 0f);
            if (idx_visemeE >= 0) faceMesh.SetBlendShapeWeight(idx_visemeE, 0f);
        }
    }
}