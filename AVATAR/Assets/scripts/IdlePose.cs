using UnityEngine;

public class IdlePose : MonoBehaviour
{
    [Header("Left Arm")]
    public Transform leftShoulder;
    public Transform leftArm;
    public Transform leftForeArm;
    public Transform leftHand;

    [Header("Right Arm")]
    public Transform rightShoulder;
    public Transform rightArm;
    public Transform rightForeArm;
    public Transform rightHand;

    [Header("Tuning")]
    public float armDrop = 70f;
    public float elbowBend = 8f;

    void Start()
    {
        ApplyPose();
    }

    void ApplyPose()
    {
        // LEFT ARM - rotate DOWN
        leftArm.Rotate(Vector3.forward, -armDrop, Space.World);
        leftForeArm.Rotate(Vector3.forward, elbowBend, Space.World);

        // RIGHT ARM - rotate DOWN
        rightArm.Rotate(Vector3.forward, armDrop, Space.World);
        rightForeArm.Rotate(Vector3.forward, -elbowBend, Space.World);

        // Keep hands neutral
        leftHand.localRotation = Quaternion.identity;
        rightHand.localRotation = Quaternion.identity;
    }
}