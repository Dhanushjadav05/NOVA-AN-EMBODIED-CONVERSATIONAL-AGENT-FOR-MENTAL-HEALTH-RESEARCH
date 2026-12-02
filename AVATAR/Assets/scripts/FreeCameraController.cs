using UnityEngine;

public class FreeCameraController : MonoBehaviour
{
    public float mouseSensitivity = 2f;
    public float moveSpeed = 80f;

    public bool canMove = true;

    float rotationX = 0f;
    float rotationY = 0f;

    void Update()
    {
        // Mouse look ALWAYS works
        if (Input.GetMouseButton(1))
        {
            rotationY += Input.GetAxis("Mouse X") * mouseSensitivity;
            rotationX -= Input.GetAxis("Mouse Y") * mouseSensitivity;

            rotationX = Mathf.Clamp(rotationX, -80f, 80f);

            transform.rotation = Quaternion.Euler(rotationX, rotationY, 0f);
        }

        // Movement stops after sitting
        if (!canMove)
            return;

        float horizontal = Input.GetAxis("Horizontal");
        float vertical = Input.GetAxis("Vertical");

        Vector3 movement =
            transform.right * horizontal +
            transform.forward * vertical;

        transform.position += movement * moveSpeed * Time.deltaTime;
    }
}