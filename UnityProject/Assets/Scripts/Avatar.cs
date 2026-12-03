using UnityEngine;
using UnityEngine.InputSystem;

public class Avatar : MonoBehaviour
{
    public float xMaxDegree = 6.0f;
    public float yMaxDegree = 2.0f;
    public float screenToDegree = 10.0f;
    public float smoothTime = 0.5f;

    private float xPrevDegree = 0.0f;
    private float yPrevDegree = 0.0f;
    private float xDegreeDelta = 0.0f;
    private float yDegreeDelta = 0.0f;

    void Update()
    {
        var current = Mouse.current;
        var xValue = current.position.x.value / Screen.width - 0.5f;
        var yValue = current.position.y.value / Screen.height - 0.5f;

        var xTargetDegree = Mathf.Clamp(xValue * screenToDegree, -xMaxDegree, xMaxDegree);
        var yTargetDegree = Mathf.Clamp(yValue * screenToDegree, -yMaxDegree, yMaxDegree);

        var xDegree = Mathf.SmoothDampAngle(xPrevDegree, xTargetDegree, ref xDegreeDelta, smoothTime, Mathf.Infinity);
        var yDegree = Mathf.SmoothDampAngle(yPrevDegree, yTargetDegree, ref yDegreeDelta, smoothTime, Mathf.Infinity);

        transform.rotation = Quaternion.Euler(new Vector3(yDegree, -xDegree, 0.0f));
        xPrevDegree = xDegree;
        yPrevDegree = yDegree;
    }
}
