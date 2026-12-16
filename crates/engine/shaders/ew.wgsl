// Elementwise ops on X (n elements). mode 0: X = silu(X); 1: X += a * Y;
// 2: X = a * X + b; 3: X += Y (Y offset by b elements, as bits); 4: X =
// gelu(X), exact (erf) form; 5: X = gelu(X), tanh approximation (PyTorch's
// `gelu_pytorch_tanh`); 6: X = quick GELU, x·σ(1.702x) (CLIP's `quick_gelu`);
// 7: X = clamp(X, a, b); 8: X = max(X, 0) (ReLU).
struct Params {
    n: u32,
    mode: u32,
    a: f32,
    b: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;

// erf with Abramowitz & Stegun 7.1.26 (absolute error below 1.5e-7).
fn erf(x: f32) -> f32 {
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - p * exp(-a * a));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n) {
        return;
    }
    let x = X[i];
    switch P.mode {
        case 0u: {
            X[i] = x / (1.0 + exp(-x));
        }
        case 1u: {
            X[i] = x + P.a * Y[i];
        }
        case 2u: {
            X[i] = P.a * x + P.b;
        }
        case 4u: {
            X[i] = 0.5 * x * (1.0 + erf(x * 0.7071067811865476));
        }
        case 5u: {
            // tanh saturates long before |u| = 10; clamping keeps exp in range.
            let u = clamp(0.7978845608028654 * (x + 0.044715 * x * x * x), -10.0, 10.0);
            X[i] = 0.5 * x * (1.0 + tanh(u));
        }
        case 6u: {
            X[i] = x / (1.0 + exp(-1.702 * x));
        }
        case 7u: {
            X[i] = clamp(x, P.a, P.b);
        }
        case 8u: {
            X[i] = max(x, 0.0);
        }
        default: {
            X[i] = x + Y[i + bitcast<u32>(P.b)];
        }
    }
}
