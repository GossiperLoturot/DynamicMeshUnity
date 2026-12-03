using UnityEngine;
using UnityEngine.InputSystem;

public struct MotionState
{
    public Vector3 Position;
    public Vector3 Velocity;
}

public struct MotionDerivative
{
    public Vector3 DerivPosition;
    public Vector3 DerivVelocity;
}

public class Control : MonoBehaviour
{
    public InputActionReference _actionRef;
    public Rigidbody _rg;
    public float _speed;
    public float _smoothTime;

    private Vector3 _inputValue;
    private Vector3 _currentVelocity;

    void OnEnable()
    {
        _actionRef.action.Enable();
        _actionRef.action.performed += OnInput;
        _actionRef.action.canceled += OnInput;
    }

    void OnDisable()
    {
        _actionRef.action.performed -= OnInput;
        _actionRef.action.canceled -= OnInput;
        _actionRef.action.Disable();
    }

    void OnInput(InputAction.CallbackContext context)
    {
        var input2d = context.ReadValue<Vector2>();
        _inputValue = new Vector3(input2d.x, 0.0f, input2d.y);
    }

    // First-order velocity delay system on RK4.
    void FixedUpdate()
    {
        var lambda = 3.0f / Mathf.Max(_smoothTime, 1e-4f);
        var referenceVelocity = _speed * Vector3.Normalize(_inputValue);
        var currentState = new MotionState
        {
            Position = _rg.position,
            Velocity = _currentVelocity,
        };
        var nextState = StepRk4(currentState, Time.deltaTime, (state) => {
            return new MotionDerivative
            {
                DerivPosition = state.Velocity,
                DerivVelocity = lambda * (referenceVelocity - state.Velocity),
            };
        });
        _rg.MovePosition(nextState.Position);
        _currentVelocity = nextState.Velocity;
    }

    private static MotionState StepRk4(in MotionState state, float dt, System.Func<MotionState, MotionDerivative> dynamics)
    {
        var k1 = dynamics.Invoke(state);

        var s2 = AdvanceState(state, k1, 0.5f * dt);
        var k2 = dynamics.Invoke(s2);

        var s3 = AdvanceState(state, k2, 0.5f * dt);
        var k3 = dynamics.Invoke(s3);

        var s4 = AdvanceState(state, k3, dt);
        var k4 = dynamics.Invoke(s4);

        const float invSix = 1.0f / 6.0f;
        var derivPosition = invSix * (k1.DerivPosition + 2.0f * k2.DerivPosition + 2.0f * k3.DerivPosition + k4.DerivPosition);
        var derivVelocity = invSix * (k1.DerivVelocity + 2.0f * k2.DerivVelocity + 2.0f * k3.DerivVelocity + k4.DerivVelocity);

        return new MotionState
        {
            Position = state.Position + dt * derivPosition,
            Velocity = state.Velocity + dt * derivVelocity
        };
    }

    private static MotionState AdvanceState(in MotionState state, in MotionDerivative deriv, float stepScale)
    {
        return new MotionState
        {
            Position = state.Position + stepScale * deriv.DerivPosition,
            Velocity = state.Velocity + stepScale * deriv.DerivVelocity
        };
    }
}
