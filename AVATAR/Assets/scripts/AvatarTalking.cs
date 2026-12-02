using UnityEngine;

public class AvatarTalking : MonoBehaviour
{
    public Transform head;
    public Transform leftEye;
    public Transform rightEye;
    public Transform body;
    public AudioSource audioSource;

    public float headMovement = 2f;
    public float headSpeed = 2f;

    public float bodyMovement = 0.5f;
    public float bodySpeed = 1.5f;

    public float eyeMovement = 1f;
    public float eyeSpeed = 2f;

    public float blinkInterval = 3f;
    public float blinkSpeed = 8f;

    public float speakingMovement = 1.5f;
    public float speakingSpeed = 12f;

    private float nextBlinkTime;
    private bool blinking = false;

    private float[] audioData = new float[64];

    private Quaternion headStartRotation;
    private Quaternion leftEyeStartRotation;
    private Quaternion rightEyeStartRotation;
    private Quaternion bodyStartRotation;

    void Start()
    {
        if (head != null)
            headStartRotation = head.localRotation;

        if (leftEye != null)
            leftEyeStartRotation = leftEye.localRotation;

        if (rightEye != null)
            rightEyeStartRotation = rightEye.localRotation;

        if (body != null)
            bodyStartRotation = body.localRotation;

        nextBlinkTime = Time.time + blinkInterval;
    }

    void Update()
    {
        Blink();

        if (audioSource != null && audioSource.isPlaying)
        {
            // HEAD MOVEMENT + SPEAKING MOVEMENT
            if (head != null)
            {
                float headMove =
                    Mathf.Sin(Time.time * headSpeed) * headMovement;

                float speakingMove = GetSpeakingMovement();

                head.localRotation =
                    headStartRotation *
                    Quaternion.Euler(
                        headMove + speakingMove,
                        0f,
                        0f
                    );
            }

            // EYE MOVEMENT
            if (leftEye != null)
            {
                float eyeMove =
                    Mathf.Sin(Time.time * eyeSpeed) * eyeMovement;

                leftEye.localRotation =
                    leftEyeStartRotation *
                    Quaternion.Euler(0f, eyeMove, 0f);
            }

            if (rightEye != null)
            {
                float eyeMove =
                    Mathf.Sin(Time.time * eyeSpeed) * eyeMovement;

                rightEye.localRotation =
                    rightEyeStartRotation *
                    Quaternion.Euler(0f, eyeMove, 0f);
            }

            // BODY MOVEMENT
            if (body != null)
            {
                float bodyMove =
                    Mathf.Sin(Time.time * bodySpeed) * bodyMovement;

                body.localRotation =
                    bodyStartRotation *
                    Quaternion.Euler(0f, 0f, bodyMove);
            }
        }
        else
        {
            // AUDIO FINISHED → RETURN TO NORMAL

            if (head != null)
            {
                head.localRotation = Quaternion.Slerp(
                    head.localRotation,
                    headStartRotation,
                    Time.deltaTime * 5f
                );
            }

            if (leftEye != null)
            {
                leftEye.localRotation = Quaternion.Slerp(
                    leftEye.localRotation,
                    leftEyeStartRotation,
                    Time.deltaTime * 5f
                );
            }

            if (rightEye != null)
            {
                rightEye.localRotation = Quaternion.Slerp(
                    rightEye.localRotation,
                    rightEyeStartRotation,
                    Time.deltaTime * 5f
                );
            }

            if (body != null)
            {
                body.localRotation = Quaternion.Slerp(
                    body.localRotation,
                    bodyStartRotation,
                    Time.deltaTime * 5f
                );
            }
        }
    }

    // --------------------------------
    // BLINK
    // --------------------------------

    void Blink()
    {
        if (leftEye == null || rightEye == null)
            return;

        if (!blinking && Time.time >= nextBlinkTime)
        {
            blinking = true;

            nextBlinkTime =
                Time.time +
                blinkInterval +
                Random.Range(0f, 2f);
        }

        if (blinking)
        {
            float blink =
                Mathf.PingPong(Time.time * blinkSpeed, 1f);

            leftEye.localScale =
                new Vector3(1f, 1f - blink, 1f);

            rightEye.localScale =
                new Vector3(1f, 1f - blink, 1f);

            if (blink < 0.05f)
            {
                blinking = false;

                leftEye.localScale = Vector3.one;
                rightEye.localScale = Vector3.one;
            }
        }
    }

    // --------------------------------
    // AUDIO SPEAKING MOVEMENT
    // --------------------------------

    float GetSpeakingMovement()
    {
        if (audioSource == null)
            return 0f;

        float volume = 0f;
        try
        {
            audioSource.GetOutputData(audioData, 0);
            for (int i = 0; i < audioData.Length; i++)
            {
                volume += Mathf.Abs(audioData[i]);
            }
            volume /= audioData.Length;
        }
        catch { }

        // WebGL fallback when GetOutputData returns zeros
        if (volume < 0.001f && audioSource.isPlaying)
        {
            volume = 0.04f + 0.02f * Mathf.Sin(Time.time * 6f);
        }

        float movement =
            volume *
            speakingMovement *
            Mathf.Sin(Time.time * speakingSpeed);

        return movement;
    }
}