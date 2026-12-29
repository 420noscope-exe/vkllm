//! Image generation through `/api/generate` (and `/api/chat`), like Ollama's
//! experimental image models: `width`, `height` and `steps` in the request,
//! progress as `completed`/`total`, the PNG base64-encoded in `image`.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::manager::{ApiError, want_image};
use crate::util::{base64, now_rfc3339};
use crate::{Reply, Server};

enum Ev {
    Progress(usize, usize),
    Done { png: Vec<u8>, load: Duration, total: Duration },
}

fn num(req: &Value, key: &str) -> Option<u64> {
    req.get(key).and_then(Value::as_u64).or_else(|| req.get("options").and_then(|o| o.get(key)).and_then(Value::as_u64))
}

/// Generates an image for `prompt` with the image model named in `req`.
pub fn generate(srv: &Server, req: &Value, prompt: String, reply: &mut Reply, chat: bool) -> std::io::Result<()> {
    let model = req.get("model").and_then(Value::as_str).unwrap_or_default().to_owned();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(true);
    let width = num(req, "width").unwrap_or(1024) as usize;
    let height = num(req, "height").unwrap_or(1024) as usize;
    // 0: the model's default (4 for FLUX.2 [klein], 9 for Z-Image-Turbo).
    let steps = num(req, "steps").unwrap_or(0) as usize;
    let seed = num(req, "seed")
        .unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64));
    let keep_alive = req.get("keep_alive").and_then(crate::util::parse_keep_alive);
    let (tx, rx) = mpsc::channel::<Result<Ev, ApiError>>();
    let want = match want_image(&srv.store, &model) {
        Ok(w) => w,
        Err(e) => return reply.error(&e),
    };
    srv.models.submit(
        want,
        Box::new(move |model| {
            let t0 = Instant::now();
            let r = model.and_then(|(m, load)| {
                let r = engine::image::ImageRequest { prompt: &prompt, width, height, steps, seed };
                let out = m.image()?.model.generate(&r, &mut |i, n| {
                    let _ = tx.send(Ok(Ev::Progress(i, n)));
                })?;
                let png = engine::image::png::encode_rgb(out.width, out.height, &out.rgb);
                Ok(Ev::Done { png, load, total: load + t0.elapsed() })
            });
            let _ = tx.send(r);
            keep_alive
        }),
    );

    let base = |v: Value| -> Value {
        let mut out = json!({ "model": model, "created_at": now_rfc3339() });
        if let (Value::Object(o), Value::Object(add)) = (&mut out, v) {
            o.extend(add);
        }
        out
    };
    let mut started = false;
    for ev in rx {
        match ev {
            Err(e) => {
                if started {
                    return reply.line(&json!({ "error": e.msg }));
                }
                return reply.error(&e);
            }
            Ok(Ev::Progress(i, n)) => {
                if stream {
                    if !started {
                        reply.start_ndjson()?;
                        started = true;
                    }
                    reply.line(&base(json!({ "completed": i, "total": n, "done": false })))?;
                }
            }
            Ok(Ev::Done { png, load, total }) => {
                let b64 = base64(&png);
                let mut v = if chat {
                    json!({ "message": { "role": "assistant", "content": "", "images": [b64] } })
                } else {
                    json!({ "response": "", "image": b64 })
                };
                v["done"] = json!(true);
                v["done_reason"] = json!("stop");
                v["total_duration"] = json!(total.as_nanos() as u64);
                v["load_duration"] = json!(load.as_nanos() as u64);
                let v = base(v);
                if stream {
                    if !started {
                        reply.start_ndjson()?;
                    }
                    reply.line(&v)?;
                    return reply.end();
                }
                return reply.json(200, &v);
            }
        }
    }
    reply.error(&ApiError::internal("image generation stopped unexpectedly"))
}
