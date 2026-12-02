using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Controls conversational facial expressions (neutral, smile, sad, angry, surprised, concerned)
/// using ARKit blendshapes on the Ready Player Me Avatar mesh.
/// Does NOT touch or interfere with viseme blendshapes (viseme_*) used by LipSync.
/// </summary>
public class FacialExpressionController : MonoBehaviour
{
    [Header("Face Mesh Target")]
    [Tooltip("SkinnedMeshRenderer containing Ready Player Me ARKit facial blendshapes")]
    public SkinnedMeshRenderer faceMesh;

    [Header("Transition Settings")]
    [Tooltip("Speed of expression lerping")]
    public float transitionSpeed = 4.0f;

    private class BlendShapeChannel
    {
        public int index;
        public float currentWeight;
        public float targetWeight;

        public BlendShapeChannel(int index)
        {
            this.index = index;
            this.currentWeight = 0f;
            this.targetWeight = 0f;
        }
    }

    private Dictionary<string, BlendShapeChannel> channels = new Dictionary<string, BlendShapeChannel>();
    private string currentEmotion = "neutral";

    void Awake()
    {
        if (faceMesh == null)
            faceMesh = GetComponentInChildren<SkinnedMeshRenderer>();
    }

    void Start()
    {
        if (faceMesh == null)
            faceMesh = GetComponentInChildren<SkinnedMeshRenderer>();

        if (faceMesh != null && faceMesh.sharedMesh != null)
        {
            // Register specific ARKit expression blendshapes (strictly NO viseme_* blendshapes)
            RegisterBlendShape("mouthSmileLeft");
            RegisterBlendShape("mouthSmileRight");
            RegisterBlendShape("mouthFrownLeft");
            RegisterBlendShape("mouthFrownRight");
            RegisterBlendShape("browInnerUp");
            RegisterBlendShape("browDownLeft");
            RegisterBlendShape("browDownRight");
            RegisterBlendShape("browOuterUpLeft");
            RegisterBlendShape("browOuterUpRight");
            RegisterBlendShape("eyeSquintLeft");
            RegisterBlendShape("eyeSquintRight");
            RegisterBlendShape("cheekSquintLeft");
            RegisterBlendShape("cheekSquintRight");

            // Guarantee a clean neutral face on scene start
            ResetToNeutralImmediate();
        }
        else
        {
            Debug.LogWarning("[FacialExpressionController] Face SkinnedMeshRenderer is missing!");
        }
    }

    private void RegisterBlendShape(string shapeName)
    {
        int idx = faceMesh.sharedMesh.GetBlendShapeIndex(shapeName);
        if (idx >= 0)
        {
            channels[shapeName] = new BlendShapeChannel(idx);
        }
    }

    void Update()
    {
        if (faceMesh == null || channels.Count == 0)
            return;

        foreach (var kvp in channels)
        {
            BlendShapeChannel ch = kvp.Value;
            if (Mathf.Abs(ch.currentWeight - ch.targetWeight) > 0.01f)
            {
                ch.currentWeight = Mathf.Lerp(ch.currentWeight, ch.targetWeight, Time.deltaTime * transitionSpeed);
                faceMesh.SetBlendShapeWeight(ch.index, ch.currentWeight);
            }
            else if (ch.currentWeight != ch.targetWeight)
            {
                ch.currentWeight = ch.targetWeight;
                faceMesh.SetBlendShapeWeight(ch.index, ch.currentWeight);
            }
        }
    }

    /// <summary>
    /// Sets target emotion: neutral, smile, sad, angry, surprised, concerned, thoughtful, curious.
    /// </summary>
    public void SetEmotion(string emotion)
    {
        currentEmotion = string.IsNullOrEmpty(emotion) ? "neutral" : emotion.ToLower();

        // Reset all targets to 0
        foreach (var kvp in channels)
        {
            kvp.Value.targetWeight = 0f;
        }

        switch (currentEmotion)
        {
            case "smile":
                SetTarget("mouthSmileLeft", 25f);
                SetTarget("mouthSmileRight", 25f);
                SetTarget("cheekSquintLeft", 12f);
                SetTarget("cheekSquintRight", 12f);
                break;

            case "sad":
                SetTarget("mouthFrownLeft", 20f);
                SetTarget("mouthFrownRight", 20f);
                SetTarget("browInnerUp", 25f);
                break;

            case "angry":
                SetTarget("browDownLeft", 30f);
                SetTarget("browDownRight", 30f);
                SetTarget("eyeSquintLeft", 15f);
                SetTarget("eyeSquintRight", 15f);
                break;

            case "surprised":
                SetTarget("browOuterUpLeft", 35f);
                SetTarget("browOuterUpRight", 35f);
                SetTarget("browInnerUp", 20f);
                break;

            case "concerned":
                SetTarget("browInnerUp", 30f);
                SetTarget("browDownLeft", 15f);
                SetTarget("browDownRight", 15f);
                break;

            case "thoughtful":
                SetTarget("browInnerUp", 15f);
                SetTarget("eyeSquintLeft", 15f);
                SetTarget("eyeSquintRight", 15f);
                break;

            case "curious":
                SetTarget("browOuterUpLeft", 25f);
                SetTarget("browOuterUpRight", 25f);
                SetTarget("browInnerUp", 10f);
                break;

            case "neutral":
            default:
                // All targets remain 0 (calm neutral face)
                break;
        }

        Debug.Log($"[FacialExpressionController] Expression set to: '{currentEmotion}'");
    }

    /// <summary>
    /// Smoothly transitions the avatar face back to neutral.
    /// </summary>
    public void ResetToNeutral()
    {
        SetEmotion("neutral");
    }

    /// <summary>
    /// Immediately snaps all expression blendshapes to zero.
    /// </summary>
    public void ResetToNeutralImmediate()
    {
        currentEmotion = "neutral";
        foreach (var kvp in channels)
        {
            BlendShapeChannel ch = kvp.Value;
            ch.targetWeight = 0f;
            ch.currentWeight = 0f;
            faceMesh.SetBlendShapeWeight(ch.index, 0f);
        }
    }

    private void SetTarget(string shapeName, float targetWeight)
    {
        if (channels.TryGetValue(shapeName, out BlendShapeChannel ch))
        {
            ch.targetWeight = targetWeight;
        }
    }
}
