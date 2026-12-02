using UnityEngine;
using UnityEngine.InputSystem;

public class TherapistMovement : MonoBehaviour
{
    public float moveSpeed = 2f;

    public InputActionReference moveAction;

    private void OnEnable()
    {
        moveAction.action.Enable();
    }

    private void OnDisable()
    {
        moveAction.action.Disable();
    }

    private void Update()
    {
        Vector2 input = moveAction.action.ReadValue<Vector2>();

        Vector3 movement = new Vector3(
            input.x,
            0f,
            input.y
        );

        transform.Translate(
            movement * moveSpeed * Time.deltaTime,
            Space.World
        );
    }
}