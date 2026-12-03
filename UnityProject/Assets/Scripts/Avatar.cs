using UnityEngine;
using UnityEngine.InputSystem;

public class Avatar : MonoBehaviour
{
    // Lean
    [Header("Lean")]
    public InputActionReference _actionRef;
    public float _xMaxDegree = 6.0f;
    public float _yMaxDegree = 2.0f;
    public float _screenToDegree = 10.0f;
    public float _smoothTime = 0.5f;

    private Vector2 _inputValue;
    private float _xPrevDegree = 0.0f;
    private float _yPrevDegree = 0.0f;
    private float _xDegreeDelta = 0.0f;
    private float _yDegreeDelta = 0.0f;

    // Wave
    [Header("Wave")]
    public float _waveAmplitude = 0.1f;
    public float _waveFrequency = 1.0f;

    // Blink
    [Header("Blink")]
    public int _crtSize = 2048;
    public Shader _crtShader;
    public float _crtTau = 0.1f;
    public Texture2D _normalTexture;
    public Texture2D _blinkTexture;
    public Texture2D _normalHeight;
    public Texture2D _blinkHeight;

    public float _waitTime = 6.0f;
    public float _blinkTime = 0.2f;

    private Material _material;
    private Material _fallback;
    private CustomRenderTexture _crtTexture;
    private CustomRenderTexture _crtHeight;
    private Material _crtTextureMaterial;
    private Material _crtHeightMaterial;

    void OnEnable()
    {
        if (_actionRef != null)
        {
            _actionRef.action.Enable();
            _actionRef.action.performed += OnInput;
            _actionRef.action.canceled += OnInput;
        }

        var renderer = GetComponent<MeshRenderer>();
        _fallback = renderer.sharedMaterial;  // get current material.
        _material = renderer.material;  // instancing main material.

        // texture map
        _crtTextureMaterial = new Material(_crtShader);
        _crtTextureMaterial.SetTexture("_Target", _normalTexture);
        _crtTextureMaterial.SetFloat("_Tau", _crtTau);
        _crtTexture = new CustomRenderTexture(_crtSize, _crtSize, UnityEngine.Experimental.Rendering.GraphicsFormat.R8G8B8A8_SRGB);
        _crtTexture.depthStencilFormat = UnityEngine.Experimental.Rendering.GraphicsFormat.None;
        _crtTexture.material = _crtTextureMaterial;
        _crtTexture.updateMode = CustomRenderTextureUpdateMode.Realtime;
        _crtTexture.doubleBuffered = true;

        // height map
        _crtHeightMaterial = new Material(_crtShader);
        _crtHeightMaterial.SetTexture("_Target", _normalHeight);
        _crtHeightMaterial.SetFloat("_Tau", _crtTau);
        _crtHeight = new CustomRenderTexture(_crtSize, _crtSize, UnityEngine.Experimental.Rendering.GraphicsFormat.R8_SNorm);
        _crtHeight.depthStencilFormat = UnityEngine.Experimental.Rendering.GraphicsFormat.None;
        _crtHeight.material = _crtHeightMaterial;
        _crtHeight.updateMode = CustomRenderTextureUpdateMode.Realtime;
        _crtHeight.doubleBuffered = true;

        _material.SetTexture("_BaseMap", _crtTexture);
        _material.SetTexture("_HeightMap", _crtHeight);
    }

    void OnDisable()
    {
        if (_actionRef != null)
        {
            _actionRef.action.performed -= OnInput;
            _actionRef.action.canceled -= OnInput;
            _actionRef.action.Disable();
        }

        var renderer = GetComponent<MeshRenderer>();
        renderer.material = _fallback;

        // destroy dynamic resources.
        DestroyImmediate(_material);
        DestroyImmediate(_crtTexture);
        DestroyImmediate(_crtHeight);
        DestroyImmediate(_crtTextureMaterial);
        DestroyImmediate(_crtHeightMaterial);
    }

    void OnInput(InputAction.CallbackContext context)
    {
        _inputValue = context.ReadValue<Vector2>();
    }

    // Modify transform.rotation
    void LeanUpdate()
    {
        var xValue = _inputValue.x / Screen.width - 0.5f;
        var yValue = _inputValue.y / Screen.height - 0.5f;

        var xTargetDegree = Mathf.Clamp(xValue * _screenToDegree, -_xMaxDegree, _xMaxDegree);
        var yTargetDegree = Mathf.Clamp(yValue * _screenToDegree, -_yMaxDegree, _yMaxDegree);

        var xDegree = Mathf.SmoothDampAngle(_xPrevDegree, xTargetDegree, ref _xDegreeDelta, _smoothTime, Mathf.Infinity);
        var yDegree = Mathf.SmoothDampAngle(_yPrevDegree, yTargetDegree, ref _yDegreeDelta, _smoothTime, Mathf.Infinity);

        transform.rotation = Quaternion.Euler(new Vector3(-yDegree, xDegree, 0.0f));
        _xPrevDegree = xDegree;
        _yPrevDegree = yDegree;
    }

    // Modify transform.position
    void WaveUpdate()
    {
        var wave = _waveAmplitude * Mathf.Sin(_waveFrequency * Time.time);
        transform.position = new Vector3(0.0f, wave, 0.0f);
    }

    // Modify Material
    void BlinkUpdate()
    {
        if (Time.time % (_waitTime + _blinkTime) > _blinkTime)
        {
            _crtTextureMaterial.SetTexture("_Target", _normalTexture);
            _crtHeightMaterial.SetTexture("_Target", _normalHeight);
        }
        else
        {
            _crtTextureMaterial.SetTexture("_Target", _blinkTexture);
            _crtHeightMaterial.SetTexture("_Target", _blinkHeight);
        }
    }

    void Update()
    {
        LeanUpdate();
        WaveUpdate();
        BlinkUpdate();
    }
}
