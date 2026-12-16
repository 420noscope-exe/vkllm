//! Gemma 4's audio encoder (`gemma4a`, in the E2B and E4B models'
//! projector): from a sound file to the embeddings that take the place of its
//! tokens in the text model's input. It follows llama.cpp's `tools/mtmd`
//! (`models/gemma4a.cpp`, the `gemma4a` preprocessor in `mtmd-audio.cpp`, the
//! decoding in `mtmd-helper.cpp`), which Ollama runs for these models.
//!
//! **Decoding.** WAV (integer PCM or floats), MP3 and FLAC, mixed down to
//! mono (the channels' mean) and brought to 16 kHz as llama.cpp's server
//! does by default, with miniaudio's linear resampler: linear interpolation
//! plus a 4th-order Butterworth low-pass (two biquads) at the lower rate's
//! Nyquist frequency, run on the input when the rate goes down and on the
//! output when it goes up.
//!
//! **Features.** The samples are cut into 30-second segments, each encoded on
//! its own (all of a file's segments sit between one `<|audio>` and
//! `<audio|>`). A segment gets 160 zeros before it and enough after it for
//! whole frames; frames of 512 samples every 160, each windowed by a periodic
//! Hann window 320 long (zeros after), the magnitude of the spectrum through
//! 128 triangular mel filters (HTK scale, 0 to 8 kHz, not area-normalized),
//! floored at 0.001, natural log.
//!
//! **Subsampling** (on the host): twice, a 3×3 convolution with stride 2 over
//! time and frequency (frequency padded with a zero on each side, time with a
//! zero frame on each side), LayerNorm over the channels (weight only), ReLU:
//! the 128 mel bins become 32 and the time steps a quarter, one token per 40
//! ms. A step's 32 frequencies × 32 channels (channels fastest) go through
//! `a.input_projection`.
//!
//! **Conformer** (on the GPU), `block_count` layers 1024 wide: a half-step
//! FFN (RMS norm, up, SiLU, down, RMS norm, half added to the residual);
//! local self-attention: RMS norm, q, k, v; each step attends to itself and
//! the 11 before it (llama.cpp's blocked form: `chunk_size` 12, `max_past`
//! 12); q scaled by `1/(√128 · ln 2)` times `per_dim_scale`, k by
//! `ln(1 + e)/ln 2`; the score of the key `d` steps back is `q·k + q·r_d`,
//! `r_d` the projection (`attn_k_rel`) of a sinusoidal embedding of d
//! (timescales 1 to 10⁴ over the width, sines then cosines); soft cap 50
//! (`50 tanh(s/50)`), softmax, values, output projection, RMS norm, residual;
//! a convolution module: RMS norm, `conv_pw1` to twice the width, GLU (first
//! half times the sigmoid of the second), a causal depthwise convolution 5
//! wide over time, RMS norm, SiLU, `conv_pw2`, residual; a second half-step
//! FFN; an RMS norm. Then `a.pre_encode.out` (with bias), an RMS norm (no
//! weight) and `mm.a.input_projection` to the text model's width. Every
//! linear is "clippable" (see `gemma_vision`): clamps of its input and of its
//! product where the file has them. (The file's `conv_norm` and `norm_conv`
//! are swapped, as llama.cpp notes: `conv_norm` is the norm before
//! `conv_pw1`.)
//!
//! In the text model the audio's tokens are causal, like text (see
//! `model/images.rs`).

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgufFile, TensorInfo};
use gpu::{Access, Buffer, BufferSlice, Device, Kernel, Recorder};

use crate::gemma_vision::Clip;
use crate::image::ops::{Mat, Ops, fs};
use crate::image::tensors::HostMatrix;
use crate::kernels::{AudioAttnParams, GluDwconvParams, Push, groups_1d, make};
use crate::vision_prep::{floats, tensor};

/// The encoder's sample rate.
pub const SAMPLE_RATE: u32 = 16000;
/// Samples per FFT frame.
const N_FFT: usize = 512;
/// Samples of the Hann window (the rest of a frame is zeros).
const WINDOW: usize = 320;
/// Samples between frames.
const HOP: usize = 160;
/// Seconds per segment (each encoded on its own).
const SEGMENT_SECONDS: usize = 30;
/// The mel floor before the log.
const MEL_FLOOR: f32 = 0.001;
/// Keys a step attends to: itself and the ones before it.
const ATTN_CTX: usize = 12;
/// Attention soft cap.
const SOFTCAP: f32 = 50.0;
/// Norm epsilon (llama.cpp's, which overrides the file's misconverted value).
const EPS: f32 = 1e-6;

/// Whether `bytes` are a sound file the decoder reads: WAV, MP3 (as Ollama
/// tells them from images) or FLAC.
pub fn is_audio(bytes: &[u8]) -> bool {
    let wav = bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE";
    let mp3 = bytes.starts_with(b"ID3") || (bytes.len() >= 2 && bytes[0] == 0xff && bytes[1] & 0xe0 == 0xe0);
    wav || mp3 || bytes.starts_with(b"fLaC")
}

/// Whether the projector file `f` holds Gemma 4's audio encoder.
pub fn is_projector(f: &GgufFile) -> bool {
    f.architecture() == Some("clip")
        && f.get_bool("clip.has_audio_encoder").unwrap_or(false)
        && f.get_str("clip.audio.projector_type").or(f.get_str("clip.projector_type")) == Some("gemma4a")
}

/// Shapes of the encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmaAudioConfig {
    /// Conformer width.
    pub width: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// FFN hidden width.
    pub n_ff: usize,
    /// Mel bins.
    pub n_mel: usize,
    /// Output channels of the two subsampling convolutions.
    pub ch: [usize; 2],
    /// Width of `a.pre_encode.out`'s output.
    pub n_proj: usize,
    /// Embedding width (the text model's).
    pub n_out: usize,
    /// Depthwise convolution width.
    pub conv_k: usize,
}

impl GemmaAudioConfig {
    /// Reads the shapes from the projector `f`.
    pub fn from_gguf(f: &GgufFile) -> Result<GemmaAudioConfig> {
        ensure!(is_projector(f), "the projector holds no Gemma 4 audio encoder");
        let u = |k: &str| f.get_u64(k).map(|v| v as usize).with_context(|| format!("projector is missing {k}"));
        let width = u("clip.audio.embedding_length")?;
        let n_head = u("clip.audio.attention.head_count")?;
        let conv = |i: usize| -> Result<usize> {
            let t = tensor(f, &format!("a.conv1d.{i}.weight"))?;
            ensure!(t.dims.len() == 4 && t.dims[0] == 3 && t.dims[1] == 3, "a.conv1d.{i}.weight has shape {:?}, expected 3×3 kernels", t.dims);
            Ok(t.dims[3] as usize)
        };
        let ch = [conv(0)?, conv(1)?];
        let n_mel = u("clip.audio.num_mel_bins")?;
        let pre = tensor(f, "a.pre_encode.out.weight")?;
        let proj = tensor(f, "mm.a.input_projection.weight")?;
        let dw = tensor(f, "a.blk.0.conv_dw.weight")?;
        let c = GemmaAudioConfig {
            width,
            n_layer: u("clip.audio.block_count")?,
            n_head,
            n_ff: u("clip.audio.feed_forward_length")?,
            n_mel,
            ch,
            n_proj: pre.n_rows() as usize,
            n_out: proj.n_rows() as usize,
            conv_k: dw.row_len() as usize,
        };
        ensure!(n_head > 0 && width % n_head == 0, "audio width {width} is not a multiple of {n_head} heads");
        ensure!(c.freq_out() * ch[1] == width, "the subsampling gives {} features per step, the encoder takes {width}", c.freq_out() * ch[1]);
        ensure!(pre.row_len() as usize == width && proj.row_len() as usize == c.n_proj, "unexpected audio output projection shapes");
        ensure!(c.conv_k >= 1 && dw.n_rows() as usize == width, "a.blk.0.conv_dw.weight has shape {:?}", dw.dims);
        Ok(c)
    }

    /// Dimensions per head.
    pub fn head_dim(&self) -> usize {
        self.width / self.n_head
    }

    /// Frequencies after the subsampling.
    fn freq_out(&self) -> usize {
        ((self.n_mel - 1) / 2 + 1 - 1) / 2 + 1
    }

    /// Tokens of the longest segment.
    pub fn max_tokens(&self) -> usize {
        tokens(frames(SEGMENT_SECONDS * SAMPLE_RATE as usize))
    }
}

/// Frames of a segment of `n` samples (PyTorch's count, which llama.cpp keeps).
fn frames(n: usize) -> usize {
    (((n + WINDOW / 2) as i64 - (WINDOW as i64 + 1)) / HOP as i64 + 1).max(1) as usize
}

/// Tokens of `frames` mel frames: two stride-2 steps.
fn tokens(frames: usize) -> usize {
    ((frames - 1) / 2 + 1 - 1) / 2 + 1
}

/// One segment's log-mel features, ready for the encoder.
#[derive(Debug, Clone)]
pub struct AudioSegment {
    /// `[frame][mel]`.
    pub mel: Vec<f32>,
    pub frames: usize,
}

impl AudioSegment {
    /// The tokens it becomes.
    pub fn n_tokens(&self) -> usize {
        tokens(self.frames)
    }
}

/// A sound file decoded and cut into segments, with its mono 16 kHz samples.
#[derive(Debug, Clone)]
pub struct GemmaAudioClip {
    pub samples: Vec<f32>,
    pub segments: Vec<AudioSegment>,
}

impl GemmaAudioClip {
    /// The tokens of all its segments.
    pub fn n_tokens(&self) -> usize {
        self.segments.iter().map(AudioSegment::n_tokens).sum()
    }
}

/// Decodes `bytes` (see [`is_audio`]) and computes the features of its
/// segments for an encoder of `n_mel` bins.
pub fn preprocess(bytes: &[u8], n_mel: usize) -> Result<GemmaAudioClip> {
    let samples = decode(bytes, SAMPLE_RATE)?;
    let segments = segments(&samples, n_mel)?;
    Ok(GemmaAudioClip { samples, segments })
}

/// The features of the 30-second segments of `samples` (mono, 16 kHz).
pub fn segments(samples: &[f32], n_mel: usize) -> Result<Vec<AudioSegment>> {
    ensure!(!samples.is_empty(), "the audio is empty");
    let filters = mel_filters(n_mel);
    let window = hann();
    let mut out = Vec::new();
    for chunk in samples.chunks(SEGMENT_SECONDS * SAMPLE_RATE as usize) {
        // 160 zeros before, and after enough for whole frames (llama.cpp's
        // `mtmd_audio_preprocessor_gemma4a::process`).
        let n = chunk.len();
        let pad_left = WINDOW / 2;
        let want = frames(n);
        let needed = (want - 1) * HOP + N_FFT;
        let total_pad = needed.saturating_sub(n).max(pad_left);
        let mut padded = vec![0f32; total_pad + n];
        padded[pad_left..pad_left + n].copy_from_slice(chunk);
        let have = (padded.len() - N_FFT) / HOP + 1;
        let nf = have.min(want);
        out.push(AudioSegment { mel: log_mel(&padded, nf, &window, &filters, n_mel), frames: nf });
    }
    Ok(out)
}

/// The periodic Hann window of [`WINDOW`] samples, zeros up to [`N_FFT`]
/// (computed in f32 as llama.cpp does).
fn hann() -> Vec<f32> {
    let mut w = vec![0f32; N_FFT];
    for (i, v) in w.iter_mut().enumerate().take(WINDOW) {
        *v = 0.5 - 0.5 * ((2.0 * std::f32::consts::PI * i as f32) / WINDOW as f32).cos();
    }
    w
}

/// Triangular mel filters on the HTK scale from 0 Hz to Nyquist, unnormalized:
/// `[mel][bin]`, `N_FFT / 2 + 1` bins (llama.cpp's
/// `fill_mel_filterbank_matrix` with `use_htk`).
fn mel_filters(n_mel: usize) -> Vec<f32> {
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let bins = N_FFT / 2 + 1;
    let step = SAMPLE_RATE as f64 / N_FFT as f64;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(0.5 * SAMPLE_RATE as f32 as f64));
    let hz: Vec<f64> = (0..n_mel + 2).map(|i| mel_to_hz(lo + (hi - lo) * (i as f64 / (n_mel + 1) as f64))).collect();
    let mut out = vec![0f32; n_mel * bins];
    for m in 0..n_mel {
        let (l, c, r) = (hz[m], hz[m + 1], hz[m + 2]);
        let (dl, dr) = ((c - l).max(1e-30), (r - c).max(1e-30));
        for k in 0..bins {
            let f = k as f64 * step;
            let w = if f >= l && f <= c {
                (f - l) / dl
            } else if f > c && f <= r {
                (r - f) / dr
            } else {
                0.0
            };
            out[m * bins + k] = w as f32;
        }
    }
    out
}

/// Log-mel features of `nf` frames of `padded`: `[frame][mel]`.
fn log_mel(padded: &[f32], nf: usize, window: &[f32], filters: &[f32], n_mel: usize) -> Vec<f32> {
    let bins = N_FFT / 2 + 1;
    let fft = Fft::new(N_FFT);
    let mut out = vec![0f32; nf * n_mel];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let per = nf.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, rows) in out.chunks_mut(per * n_mel).enumerate() {
            let fft = &fft;
            s.spawn(move || {
                let (mut re, mut im) = (vec![0f64; N_FFT], vec![0f64; N_FFT]);
                let mut mag = vec![0f64; bins];
                for (r, row) in rows.chunks_mut(n_mel).enumerate() {
                    let f0 = (ci * per + r) * HOP;
                    for j in 0..N_FFT {
                        re[j] = (window[j] * padded[f0 + j]) as f64;
                        im[j] = 0.0;
                    }
                    fft.run(&mut re, &mut im);
                    for k in 0..bins {
                        mag[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
                    }
                    for (m, v) in row.iter_mut().enumerate() {
                        let fm = &filters[m * bins..(m + 1) * bins];
                        let sum: f64 = mag.iter().zip(fm).map(|(a, &b)| a * b as f64).sum();
                        *v = (sum as f32).max(MEL_FLOOR).ln();
                    }
                }
            });
        }
    });
    out
}

/// An in-place radix-2 complex FFT of a fixed power-of-two size.
struct Fft {
    n: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Fft {
    fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two());
        let t = |i: usize| 2.0 * std::f64::consts::PI * i as f64 / n as f64;
        Fft { n, cos: (0..n / 2).map(|i| t(i).cos()).collect(), sin: (0..n / 2).map(|i| t(i).sin()).collect() }
    }

    /// `X[k] = Σ x[j] e^(−2πijk/n)`.
    fn run(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.n;
        let mut j = 0;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (c, s) = (self.cos[k * step], -self.sin[k * step]);
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
    }
}

/// Decodes a WAV, MP3 or FLAC file to mono samples at `rate` Hz (see the
/// module docs).
pub fn decode(bytes: &[u8], rate: u32) -> Result<Vec<f32>> {
    let (interleaved, channels, src_rate) = if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        decode_wav(bytes)?
    } else if bytes.starts_with(b"fLaC") {
        decode_flac(bytes)?
    } else if is_audio(bytes) {
        let d = nanomp3::decode_all::<f32>(bytes);
        let ch = d.channels.context("not a readable MP3 file")?.num() as usize;
        (d.samples, ch, d.sample_rate)
    } else {
        bail!("unknown audio format (WAV, MP3 and FLAC are supported)");
    };
    ensure!(channels > 0 && src_rate > 0, "the audio has no channels or no sample rate");
    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect()
    };
    ensure!(!mono.is_empty(), "the audio is empty");
    Ok(resample_linear(&mono, src_rate, rate))
}

/// A WAV file's samples (interleaved, as f32 the way miniaudio converts
/// them), channels and rate.
fn decode_wav(b: &[u8]) -> Result<(Vec<f32>, usize, u32)> {
    let le16 = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let le32 = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let mut fmt: Option<(u16, usize, u32, usize)> = None;
    let mut data: Option<&[u8]> = None;
    let mut o = 12;
    while o + 8 <= b.len() {
        let (id, size) = (&b[o..o + 4], le32(o + 4) as usize);
        let body = &b[o + 8..(o + 8).saturating_add(size).min(b.len())];
        match id {
            b"fmt " => {
                ensure!(body.len() >= 16, "WAV format chunk too short");
                let mut tag = le16(o + 8);
                if tag == 0xFFFE && body.len() >= 26 {
                    // WAVE_FORMAT_EXTENSIBLE: the subformat GUID starts with the tag.
                    tag = le16(o + 8 + 24);
                }
                fmt = Some((tag, le16(o + 10) as usize, le32(o + 12), le16(o + 22) as usize));
            }
            b"data" => {
                data = Some(body);
                break;
            }
            _ => {}
        }
        o += 8 + size + (size & 1);
    }
    let (tag, channels, rate, bits) = fmt.context("WAV file without a format chunk")?;
    let data = data.context("WAV file without a data chunk")?;
    let samples: Vec<f32> = match (tag, bits) {
        (1, 8) => data.iter().map(|&v| v as f32 * 0.007_843_137_f32 - 1.0).collect(),
        (1, 16) => data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 * (1.0 / 32768.0)).collect(),
        (1, 24) => data.chunks_exact(3).map(|c| ((i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32) * (1.0 / 8388608.0)).collect(),
        (1, 32) => data.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 * (1.0 / 2147483648.0)).collect(),
        (3, 32) => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        (3, 64) => data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        _ => bail!("unsupported WAV encoding (format {tag}, {bits} bits)"),
    };
    Ok((samples, channels, rate))
}

/// A FLAC file's samples (interleaved, scaled to [−1, 1)), channels and rate.
fn decode_flac(b: &[u8]) -> Result<(Vec<f32>, usize, u32)> {
    let mut r = claxon::FlacReader::new(b).context("reading the FLAC file")?;
    let info = r.streaminfo();
    let scale = 1.0 / (1u64 << (info.bits_per_sample - 1)) as f32;
    let samples = r.samples().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<Vec<f32>, _>>().context("decoding the FLAC file")?;
    Ok((samples, info.channels as usize, info.sample_rate))
}

/// A biquad section of miniaudio's low-pass filter (direct form 2 transposed).
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    r1: f32,
    r2: f32,
}

impl Biquad {
    /// `ma_lpf2` at `cutoff` Hz for `rate` Hz with quality `q`.
    fn low_pass(rate: f64, cutoff: f64, q: f64) -> Biquad {
        let w = 2.0 * std::f64::consts::PI * cutoff / rate;
        let (s, c) = (w.sin(), w.cos());
        let a = s / (2.0 * q);
        let a0 = 1.0 + a;
        Biquad {
            b0: ((1.0 - c) / 2.0 / a0) as f32,
            b1: ((1.0 - c) / a0) as f32,
            b2: ((1.0 - c) / 2.0 / a0) as f32,
            a1: ((-2.0 * c) / a0) as f32,
            a2: ((1.0 - a) / a0) as f32,
            r1: 0.0,
            r2: 0.0,
        }
    }

    fn run(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.r1;
        self.r1 = self.b1 * x - self.a1 * y + self.r2;
        self.r2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// The number of samples llama.cpp asks miniaudio's decoder for: its
/// `ma_calculate_frame_count_after_resampling`, on the rates as they are
/// (not reduced), with that function's rule for adding one.
fn resampled_len(n: u64, rate_in: u32, rate_out: u32) -> u64 {
    let (rin, rout) = (rate_in as u64, rate_out as u64);
    if n == 0 || rin == 0 || rout == 0 {
        return 0;
    }
    let count = n * rout / rin;
    let from_frac = count * (rin / rout) / rout;
    if count * (rin % rout) + from_frac <= n { count + 1 } else { count }
}

/// Mono samples from `rate_in` to `rate_out` Hz as miniaudio's decoder
/// does by default (`ma_linear_resampler`, low-pass order 4), as many as
/// llama.cpp reads ([`resampled_len`]), the last ones zero where the
/// resampler runs out of input.
fn resample_linear(x: &[f32], rate_in: u32, rate_out: u32) -> Vec<f32> {
    if rate_in == rate_out {
        return x.to_vec();
    }
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let g = gcd(rate_in, rate_out);
    let (rin, rout) = ((rate_in / g) as u64, (rate_out / g) as u64);
    let (adv_int, adv_frac) = (rin / rout, rin % rout);
    let count = resampled_len(x.len() as u64, rate_in, rate_out);
    let (lpf_rate, cutoff) = (rin.max(rout) as f64, rin.min(rout) as f64 * 0.5);
    // Two sections make the 4th-order Butterworth filter.
    let mut lpf: Vec<Biquad> =
        (0..2).map(|i| Biquad::low_pass(lpf_rate, cutoff, 1.0 / (2.0 * ((1 + 2 * i) as f64 * std::f64::consts::PI / 8.0).cos()))).collect();
    let mut filter = |v: f32| lpf.iter_mut().fold(v, |v, b| b.run(v));
    let down = rin > rout;
    let mut out = vec![0f32; count as usize];
    let (mut x0, mut x1) = (0f32, 0f32);
    let (mut t_int, mut t_frac) = (1u64, 0u64);
    let mut i = 0;
    for o in out.iter_mut() {
        while t_int > 0 && i < x.len() {
            x0 = x1;
            x1 = if down { filter(x[i]) } else { x[i] };
            i += 1;
            t_int -= 1;
        }
        if t_int > 0 {
            break;
        }
        let a = t_frac as f32 / rout as f32;
        let y = x0 + (x1 - x0) * a;
        *o = if down { y } else { filter(y) };
        t_int += adv_int;
        t_frac += adv_frac;
        if t_frac >= rout {
            t_frac -= rout;
            t_int += 1;
        }
    }
    out
}

/// A half-step FFN.
struct Ffn {
    norm: Buffer,
    up: Mat,
    up_clip: Clip,
    down: Mat,
    down_clip: Clip,
    /// The norm after it, times the half step.
    post_half: Buffer,
}

/// One conformer layer.
struct Block {
    ffn1: Ffn,
    attn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    clips: [Clip; 4],
    /// `1/(√hd · ln 2)` times `per_dim_scale`.
    q_scale: Buffer,
    k_rel: Mat,
    attn_post: Buffer,
    conv_norm: Buffer,
    pw1: Mat,
    pw1_clip: Clip,
    /// `[channel][tap]`.
    dw: Buffer,
    norm_conv: Buffer,
    pw2: Mat,
    pw2_clip: Clip,
    ffn2: Ffn,
    ln2: Buffer,
}

/// The subsampling convolutions' weights, on the host.
struct Sscp {
    /// `[out][ky][kx]` (one input channel), then LayerNorm weights.
    w0: Vec<f32>,
    n0: Vec<f32>,
    /// `[out][ky][kx][in]`.
    w1: Vec<f32>,
    n1: Vec<f32>,
}

/// Activations, sized for the longest segment.
struct Acts {
    /// Residual stream, a normed copy, a clamped copy and outputs, `[step][width]`.
    x: Buffer,
    s: Buffer,
    c: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    o: Buffer,
    t: Buffer,
    /// FFN hidden states (and the convolution module's 2 × width).
    h: Buffer,
    /// The sinusoidal embeddings of distances 0..ATTN_CTX and their projections.
    sinus: Buffer,
    rel: Buffer,
    /// After `a.pre_encode.out` and the embeddings.
    proj: Buffer,
    out: Buffer,
}

/// Gemma 4's audio encoder on one device.
pub struct GemmaAudio {
    pub cfg: GemmaAudioConfig,
    ops: Ops,
    rec: Recorder,
    attn: Kernel,
    glu_dwconv: Kernel,
    sscp: Sscp,
    in_proj: Mat,
    in_clip: Clip,
    blocks: Vec<Block>,
    pre_out: Mat,
    pre_out_clip: Clip,
    ones: Buffer,
    mm_proj: Mat,
    mm_clip: Clip,
    act: Acts,
}

/// Device memory the encoder needs for the projector `f`: weights (in GPU
/// layout) and activations.
pub fn gpu_bytes(f: &GgufFile) -> Result<u64> {
    let c = GemmaAudioConfig::from_gguf(f)?;
    let weights: u64 = f
        .tensors
        .iter()
        .filter(|t| (t.name.starts_with("a.blk.") || t.name.starts_with("mm.a.") || t.name.starts_with("a.pre_encode") || t.name.starts_with("a.input_proj")) && t.dims.len() > 1)
        .map(crate::vision_prep::weight_bytes)
        .sum::<u64>()
        + (c.n_layer * 8 * c.width * 4) as u64;
    Ok(weights + act_floats(&c) as u64 * 4 + (16 << 20))
}

/// Floats of [`Acts`].
fn act_floats(c: &GemmaAudioConfig) -> usize {
    let (n, w) = (c.max_tokens(), c.width);
    n * w * 8 + n * c.n_ff.max(2 * w) + 2 * ATTN_CTX * w + n * (c.n_proj + c.n_out)
}

/// The sinusoidal embeddings of distances `0..ATTN_CTX`, `[distance][width]`
/// (llama.cpp's `pos_emb` rows, computed in f32 as there).
fn sinusoids(width: usize) -> Vec<f32> {
    let half = width / 2;
    let inc = 10000f32.ln() / (half.max(2) - 1) as f32;
    let mut out = vec![0f32; ATTN_CTX * width];
    for d in 0..ATTN_CTX {
        let row = &mut out[d * width..(d + 1) * width];
        for i in 0..half {
            let s = d as f32 * (-(i as f32) * inc).exp();
            row[i] = s.sin();
            row[i + half] = s.cos();
        }
    }
    out
}

impl GemmaAudio {
    /// Uploads the audio encoder of the projector `f` to `dev`.
    pub fn load(dev: &Device, f: &GgufFile) -> Result<GemmaAudio> {
        let cfg = GemmaAudioConfig::from_gguf(f)?;
        let mut ops = Ops::new(dev)?;
        let mut rec = dev.recorder()?;
        let (w, hd) = (cfg.width, cfg.head_dim());
        let host = |t: &TensorInfo| -> Result<HostMatrix> {
            ensure!(crate::kernels::GPU_TYPES.contains(&t.ty), "tensor {} uses {}, which has no GPU kernel yet", t.name, t.ty.name());
            Ok(HostMatrix { ty: t.ty, m: t.n_rows() as usize, k: t.row_len() as usize, data: f.tensor_data(t).to_vec() })
        };
        let mat = |ops: &mut Ops, rec: &mut Recorder, name: &str, m: usize, k: usize| -> Result<(Mat, Clip)> {
            let t = tensor(f, &format!("{name}.weight"))?;
            ensure!(t.n_rows() as usize == m && t.row_len() as usize == k, "{name}.weight has shape {:?}, expected [{k}, {m}]", t.dims);
            let b = format!("{name}.bias");
            let bias = if f.tensor(&b).is_some() { Some(floats(f, &b)?) } else { None };
            ensure!(bias.as_ref().is_none_or(|b| b.len() == m), "{name}.bias should hold {m} values");
            Ok((ops.upload_mat(rec, &host(t)?, bias.as_deref())?, Clip::read(f, name)?))
        };
        let vecf = |name: &str, n: usize| -> Result<Vec<f32>> {
            let v = floats(f, name)?;
            ensure!(v.len() == n, "{name} should hold {n} values");
            Ok(v)
        };
        let norm = |ops: &mut Ops, rec: &mut Recorder, name: &str, scale: f32| -> Result<Buffer> {
            let v: Vec<f32> = vecf(&format!("{name}.weight"), w)?.iter().map(|x| x * scale).collect();
            ops.upload_f32(rec, &v)
        };
        ensure!(f.tensor("a.blk.0.per_dim_k_scale.weight").is_none(), "per-dimension key scales are not supported");
        let q_scale = 1.0 / (hd as f32).sqrt() / 2f32.ln();
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = format!("a.blk.{l}");
            let ffn = |ops: &mut Ops, rec: &mut Recorder, sfx: &str| -> Result<Ffn> {
                let (up, up_clip) = mat(ops, rec, &format!("{p}.ffn_up{sfx}"), cfg.n_ff, w)?;
                let (down, down_clip) = mat(ops, rec, &format!("{p}.ffn_down{sfx}"), w, cfg.n_ff)?;
                Ok(Ffn {
                    norm: norm(ops, rec, &format!("{p}.ffn_norm{sfx}"), 1.0)?,
                    up,
                    up_clip,
                    down,
                    down_clip,
                    post_half: norm(ops, rec, &format!("{p}.ffn_post_norm{sfx}"), 0.5)?,
                })
            };
            let ffn1 = ffn(&mut ops, &mut rec, "")?;
            let ffn2 = ffn(&mut ops, &mut rec, "_1")?;
            let (q, cq) = mat(&mut ops, &mut rec, &format!("{p}.attn_q"), w, w)?;
            let (k, ck) = mat(&mut ops, &mut rec, &format!("{p}.attn_k"), w, w)?;
            let (v, cv) = mat(&mut ops, &mut rec, &format!("{p}.attn_v"), w, w)?;
            let (out, co) = mat(&mut ops, &mut rec, &format!("{p}.attn_out"), w, w)?;
            let (k_rel, _) = mat(&mut ops, &mut rec, &format!("{p}.attn_k_rel"), w, w)?;
            let pds = match f.tensor(&format!("{p}.per_dim_scale.weight")) {
                Some(_) => vecf(&format!("{p}.per_dim_scale.weight"), hd)?,
                None => vec![1.0; hd],
            };
            let qs: Vec<f32> = pds.iter().map(|v| v * q_scale).collect();
            let (pw1, pw1_clip) = mat(&mut ops, &mut rec, &format!("{p}.conv_pw1"), 2 * w, w)?;
            let (pw2, pw2_clip) = mat(&mut ops, &mut rec, &format!("{p}.conv_pw2"), w, w)?;
            let dw_t = tensor(f, &format!("{p}.conv_dw.weight"))?;
            ensure!(dw_t.row_len() as usize == cfg.conv_k && dw_t.n_rows() as usize == w, "{p}.conv_dw.weight has shape {:?}", dw_t.dims);
            ensure!(f.tensor(&format!("{p}.conv_dw.bias")).is_none(), "{p}.conv_dw.bias is not supported");
            let dw = ops.upload_f32(&mut rec, &floats(f, &format!("{p}.conv_dw.weight"))?)?;
            let attn_norm = if f.tensor(&format!("{p}.attn_pre_norm.weight")).is_some() { "attn_pre_norm" } else { "ln1" };
            blocks.push(Block {
                ffn1,
                attn_norm: norm(&mut ops, &mut rec, &format!("{p}.{attn_norm}"), 1.0)?,
                q,
                k,
                v,
                out,
                clips: [cq, ck, cv, co],
                q_scale: ops.upload_f32(&mut rec, &qs)?,
                k_rel,
                attn_post: norm(&mut ops, &mut rec, &format!("{p}.attn_post_norm"), 1.0)?,
                // Swapped in the file (see the module docs).
                conv_norm: norm(&mut ops, &mut rec, &format!("{p}.conv_norm"), 1.0)?,
                pw1,
                pw1_clip,
                dw,
                norm_conv: norm(&mut ops, &mut rec, &format!("{p}.norm_conv"), 1.0)?,
                pw2,
                pw2_clip,
                ffn2,
                ln2: norm(&mut ops, &mut rec, &format!("{p}.ln2"), 1.0)?,
            });
        }
        // The subsampling, on the host: kernels as [out][ky][kx][in].
        let (c0, c1) = (cfg.ch[0], cfg.ch[1]);
        let w0 = vecf("a.conv1d.0.weight", c0 * 9)?;
        let w1_raw = vecf("a.conv1d.1.weight", c1 * c0 * 9)?;
        let mut w1 = vec![0f32; w1_raw.len()];
        for o in 0..c1 {
            for i in 0..c0 {
                for k in 0..9 {
                    w1[(o * 9 + k) * c0 + i] = w1_raw[(o * c0 + i) * 9 + k];
                }
            }
        }
        for i in 0..2 {
            ensure!(f.tensor(&format!("a.conv1d.{i}.bias")).is_none(), "a.conv1d.{i}.bias is not supported");
        }
        let sscp = Sscp { w0, n0: vecf("a.conv1d.0.norm.weight", c0)?, w1, n1: vecf("a.conv1d.1.norm.weight", c1)? };
        let (in_proj, in_clip) = mat(&mut ops, &mut rec, "a.input_projection", w, w)?;
        let (pre_out, pre_out_clip) = mat(&mut ops, &mut rec, "a.pre_encode.out", cfg.n_proj, w)?;
        ensure!(f.tensor("mm.a.soft_emb_norm.weight").is_none(), "mm.a.soft_emb_norm is not supported");
        let ones = ops.upload_f32(&mut rec, &vec![1.0; cfg.n_proj.max(w)])?;
        let (mm_proj, mm_clip) = mat(&mut ops, &mut rec, "mm.a.input_projection", cfg.n_out, cfg.n_proj)?;
        let n = cfg.max_tokens();
        let nw = n * w;
        let act = Acts {
            x: ops.buffer(nw)?,
            s: ops.buffer(nw)?,
            c: ops.buffer(n * cfg.n_ff.max(2 * w))?,
            q: ops.buffer(nw)?,
            k: ops.buffer(nw)?,
            v: ops.buffer(nw)?,
            o: ops.buffer(nw)?,
            t: ops.buffer(nw)?,
            h: ops.buffer(n * cfg.n_ff.max(2 * w))?,
            sinus: ops.upload_f32(&mut rec, &sinusoids(w))?,
            rel: ops.buffer(ATTN_CTX * w)?,
            proj: ops.buffer(n * cfg.n_proj)?,
            out: ops.buffer(n * cfg.n_out)?,
        };
        use Access::*;
        Ok(GemmaAudio {
            attn: make(dev, "audio_attn", &[Read, Read, Read, Read, Read, Write], size_of::<AudioAttnParams>())?,
            glu_dwconv: make(dev, "glu_dwconv", &[Read, Read, Write], size_of::<GluDwconvParams>())?,
            cfg,
            ops,
            rec,
            sscp,
            in_proj,
            in_clip,
            blocks,
            pre_out,
            pre_out_clip,
            ones,
            mm_proj,
            mm_clip,
            act,
        })
    }

    /// The subsampled features of `seg`: `[step][width]` (see the module docs).
    pub fn subsample(&self, seg: &AudioSegment) -> Vec<f32> {
        let c = &self.cfg;
        let (t0, f0) = (seg.frames, c.n_mel);
        let (c0, c1) = (c.ch[0], c.ch[1]);
        let (t1, f1) = ((t0 - 1) / 2 + 1, (f0 - 1) / 2 + 1);
        let (t2, f2) = ((t1 - 1) / 2 + 1, (f1 - 1) / 2 + 1);
        let s = &self.sscp;
        // First convolution: one input channel, `[t][f][c]` out.
        let mut a = vec![0f32; t1 * f1 * c0];
        par_rows(&mut a, f1 * c0, |t, row| {
            for f in 0..f1 {
                let out = &mut row[f * c0..(f + 1) * c0];
                for ky in 0..3 {
                    let ti = (2 * t + ky) as isize - 1;
                    if ti < 0 || ti >= t0 as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let fi = (2 * f + kx) as isize - 1;
                        if fi < 0 || fi >= f0 as isize {
                            continue;
                        }
                        let x = seg.mel[ti as usize * f0 + fi as usize];
                        for (o, v) in out.iter_mut().enumerate() {
                            *v += s.w0[o * 9 + ky * 3 + kx] * x;
                        }
                    }
                }
                layer_norm_relu(out, &s.n0);
            }
        });
        // Second convolution, `[t][f][c]` out: rows of the encoder's input.
        let mut b = vec![0f32; t2 * f2 * c1];
        par_rows(&mut b, f2 * c1, |t, row| {
            for f in 0..f2 {
                let out = &mut row[f * c1..(f + 1) * c1];
                for ky in 0..3 {
                    let ti = (2 * t + ky) as isize - 1;
                    if ti < 0 || ti >= t1 as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let fi = (2 * f + kx) as isize - 1;
                        if fi < 0 || fi >= f1 as isize {
                            continue;
                        }
                        let x = &a[(ti as usize * f1 + fi as usize) * c0..][..c0];
                        for (o, v) in out.iter_mut().enumerate() {
                            *v += dot(x, &s.w1[(o * 9 + ky * 3 + kx) * c0..][..c0]);
                        }
                    }
                }
                layer_norm_relu(out, &s.n1);
            }
        });
        b
    }

    /// Runs the encoder on one segment: `n_out` floats for each of its
    /// [`AudioSegment::n_tokens`] tokens, row by row.
    pub fn encode_segment(&mut self, seg: &AudioSegment) -> Result<Vec<f32>> {
        let n = seg.n_tokens();
        ensure!(n <= self.cfg.max_tokens() && seg.mel.len() == seg.frames * self.cfg.n_mel, "the audio was prepared for another model");
        let feats = self.subsample(seg);
        let nw = n * self.cfg.width;
        let GemmaAudio { ops, rec, act, .. } = self;
        ops.write(rec, &act.s, 0, &feats)?;
        let GemmaAudio { cfg, ops, rec, attn, glu_dwconv, in_proj, in_clip, blocks, pre_out, pre_out_clip, ones, mm_proj, mm_clip, act, .. } = self;
        ops.begin(rec)?;
        lin(ops, rec, in_proj, in_clip, fs(&act.s, 0, nw), &act.c, fs(&act.x, 0, nw), n)?;
        for b in blocks.iter() {
            run_block(ops, rec, cfg, b, act, attn, glu_dwconv, n)?;
        }
        let (np, no) = (n * cfg.n_proj, n * cfg.n_out);
        lin(ops, rec, pre_out, pre_out_clip, fs(&act.x, 0, nw), &act.c, fs(&act.proj, 0, np), n)?;
        ops.rms_norm(rec, fs(&act.proj, 0, np), fs(ones, 0, cfg.n_proj), fs(&act.h, 0, np), n, cfg.n_proj, EPS)?;
        lin(ops, rec, mm_proj, mm_clip, fs(&act.h, 0, np), &act.c, fs(&act.out, 0, no), n)?;
        rec.submit_and_wait().context("running the audio encoder")?;
        ops.read(rec, &act.out, 0, no)
    }

    /// The embeddings of all of a clip's segments, one after another.
    pub fn encode(&mut self, clip: &GemmaAudioClip) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(clip.n_tokens() * self.cfg.n_out);
        for seg in &clip.segments {
            out.extend(self.encode_segment(seg)?);
        }
        Ok(out)
    }
}

/// `Y = W · X` for `n` rows with `w`'s clamps; the clamped input goes to `scratch`.
#[allow(clippy::too_many_arguments)]
fn lin(ops: &Ops, rec: &mut Recorder, w: &Mat, clip: &Clip, x: BufferSlice, scratch: &Buffer, y: BufferSlice, n: usize) -> Result<()> {
    let nk = n * w.k;
    let x = match clip.inp {
        Some((lo, hi)) => {
            let c = fs(scratch, 0, nk);
            rec.copy(x, c)?;
            ops.clamp(rec, c, nk, lo, hi)?;
            c
        }
        None => x,
    };
    ops.matmul(rec, w, x, y, n, w.m, 0, false)?;
    clip.output(ops, rec, y, n * w.m)
}

/// One conformer layer over the `n` steps in `act.x`.
#[allow(clippy::too_many_arguments)]
fn run_block(ops: &Ops, rec: &mut Recorder, c: &GemmaAudioConfig, b: &Block, act: &Acts, attn: &Kernel, glu_dwconv: &Kernel, n: usize) -> Result<()> {
    let (w, ff) = (c.width, c.n_ff);
    let nw = n * w;
    let x = || fs(&act.x, 0, nw);
    let ffn = |rec: &mut Recorder, f: &Ffn| -> Result<()> {
        ops.rms_norm(rec, x(), f.norm.whole(), fs(&act.s, 0, nw), n, w, EPS)?;
        lin(ops, rec, &f.up, &f.up_clip, fs(&act.s, 0, nw), &act.c, fs(&act.h, 0, n * ff), n)?;
        ops.silu(rec, fs(&act.h, 0, n * ff), n * ff)?;
        lin(ops, rec, &f.down, &f.down_clip, fs(&act.h, 0, n * ff), &act.c, fs(&act.t, 0, nw), n)?;
        // The post norm's weight carries the half step.
        ops.rms_norm_add(rec, fs(&act.t, 0, nw), f.post_half.whole(), x(), n, w, EPS)
    };
    ffn(rec, &b.ffn1)?;
    // Attention.
    let [cq, ck, cv, co] = &b.clips;
    ops.rms_norm(rec, x(), b.attn_norm.whole(), fs(&act.s, 0, nw), n, w, EPS)?;
    lin(ops, rec, &b.q, cq, fs(&act.s, 0, nw), &act.c, fs(&act.q, 0, nw), n)?;
    lin(ops, rec, &b.k, ck, fs(&act.s, 0, nw), &act.c, fs(&act.k, 0, nw), n)?;
    lin(ops, rec, &b.v, cv, fs(&act.s, 0, nw), &act.c, fs(&act.v, 0, nw), n)?;
    ops.matmul(rec, &b.k_rel, fs(&act.sinus, 0, ATTN_CTX * w), fs(&act.rel, 0, ATTN_CTX * w), ATTN_CTX, w, 0, false)?;
    let p = AudioAttnParams {
        n: n as u32,
        n_head: c.n_head as u32,
        hd: c.head_dim() as u32,
        width: w as u32,
        ctx: ATTN_CTX as u32,
        k_scale: (1.0 + 1f32.exp()).ln() / 2f32.ln(),
        cap: SOFTCAP,
    };
    rec.dispatch(
        attn,
        &[fs(&act.q, 0, nw), fs(&act.k, 0, nw), fs(&act.v, 0, nw), fs(&act.rel, 0, ATTN_CTX * w), b.q_scale.whole(), fs(&act.o, 0, nw)],
        p.bytes(),
        [n as u32, c.n_head as u32, 1],
    )?;
    lin(ops, rec, &b.out, co, fs(&act.o, 0, nw), &act.c, fs(&act.t, 0, nw), n)?;
    ops.rms_norm_add(rec, fs(&act.t, 0, nw), b.attn_post.whole(), x(), n, w, EPS)?;
    // Convolution module.
    ops.rms_norm(rec, x(), b.conv_norm.whole(), fs(&act.s, 0, nw), n, w, EPS)?;
    lin(ops, rec, &b.pw1, &b.pw1_clip, fs(&act.s, 0, nw), &act.c, fs(&act.h, 0, 2 * nw), n)?;
    let gp = GluDwconvParams { n: n as u32, c: w as u32, k: c.conv_k as u32 };
    rec.dispatch(glu_dwconv, &[fs(&act.h, 0, 2 * nw), b.dw.whole(), fs(&act.t, 0, nw)], gp.bytes(), groups_1d(nw as u64, 256))?;
    ops.rms_norm(rec, fs(&act.t, 0, nw), b.norm_conv.whole(), fs(&act.s, 0, nw), n, w, EPS)?;
    ops.silu(rec, fs(&act.s, 0, nw), nw)?;
    lin(ops, rec, &b.pw2, &b.pw2_clip, fs(&act.s, 0, nw), &act.c, fs(&act.t, 0, nw), n)?;
    ops.add(rec, x(), fs(&act.t, 0, nw), nw)?;
    ffn(rec, &b.ffn2)?;
    // The layer's output norm, back into the residual stream.
    ops.rms_norm(rec, x(), b.ln2.whole(), fs(&act.s, 0, nw), n, w, EPS)?;
    rec.copy(fs(&act.s, 0, nw), x())
}

/// Splits `out` into rows of `row` floats and fills them with `f(index,
/// row)` on several threads.
fn par_rows(out: &mut [f32], row: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = out.len() / row.max(1);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * row).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (r, data) in chunk.chunks_mut(row).enumerate() {
                    f(ci * per + r, data);
                }
            });
        }
    });
}

/// A dot product in eight lanes.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ac.zip(bc) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// LayerNorm over `x` (weight only, no bias; eps 1e-6), then ReLU.
fn layer_norm_relu(x: &mut [f32], w: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + EPS).sqrt();
    for (v, g) in x.iter_mut().zip(w) {
        *v = ((*v - mean) * inv * g).max(0.0);
    }
}

/// Fails unless `cfg`'s output fits a text model `n_embd` wide.
pub fn check_fits(cfg: &GemmaAudioConfig, n_embd: usize) -> Result<()> {
    if cfg.n_out != n_embd {
        bail!("the audio encoder's embeddings are {} wide, the text model's {n_embd}: is the projector for this model?", cfg.n_out);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_a_plain_dft() {
        let n = 16;
        let x: Vec<f64> = (0..n).map(|i| ((i * 7 % 5) as f64 - 2.0) * 0.3 + (i as f64 * 0.4).sin()).collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; n]);
        Fft::new(n).run(&mut re, &mut im);
        for k in 0..n {
            let t = |j: usize| -2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
            let r: f64 = (0..n).map(|j| x[j] * t(j).cos()).sum();
            let i: f64 = (0..n).map(|j| x[j] * t(j).sin()).sum();
            assert!((re[k] - r).abs() < 1e-9 && (im[k] - i).abs() < 1e-9, "bin {k}");
        }
    }

    #[test]
    fn frame_and_token_counts_follow_llama_cpp() {
        // 30 s: 2999 frames, 750 tokens; 1 s: 99 frames, 25 tokens.
        assert_eq!(frames(480000), 2999);
        assert_eq!(tokens(2999), 750);
        assert_eq!(frames(16000), 99);
        assert_eq!(tokens(99), 25);
        // A clip shorter than a window still makes one frame.
        assert_eq!(frames(100), 1);
        assert_eq!(tokens(1), 1);
    }

    #[test]
    fn resampling_keeps_a_tone() {
        // 1 kHz at 48 kHz → 16 kHz: same tone, a third as many samples.
        let x: Vec<f32> = (0..4800).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48000.0).sin()).collect();
        let y = resample_linear(&x, 48000, 16000);
        // miniaudio's count adds one where the rates divide evenly.
        assert_eq!(y.len(), 1601);
        assert_eq!(resampled_len(48000, 48000, 16000), 16001);
        assert_eq!(resampled_len(44100, 44100, 16000), 16000);
        assert_eq!(resampled_len(8000, 8000, 16000), 16000);
        // Past the filter's start-up, the tone's amplitude is kept (within the
        // low-pass's droop at 1 kHz).
        let peak = y[400..].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((peak - 1.0).abs() < 0.05, "peak {peak}");
    }

    #[test]
    fn wav_pcm16_decodes() {
        let mut b = Vec::new();
        let data: Vec<i16> = vec![0, 16384, -32768, 32767];
        b.extend(b"RIFF");
        b.extend(((36 + data.len() * 2) as u32).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(16000u32.to_le_bytes());
        b.extend(32000u32.to_le_bytes());
        b.extend(2u16.to_le_bytes());
        b.extend(16u16.to_le_bytes());
        b.extend(b"data");
        b.extend(((data.len() * 2) as u32).to_le_bytes());
        for v in &data {
            b.extend(v.to_le_bytes());
        }
        assert!(is_audio(&b));
        assert_eq!(decode(&b, 16000).unwrap(), vec![0.0, 0.5, -1.0, 32767.0 / 32768.0]);
    }
}
