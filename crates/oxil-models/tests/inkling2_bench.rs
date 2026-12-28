//! Local Inkling 2 performance smoke benchmark.

use oxil_backend::ComputeBackend;
use oxil_models::inkling2::Inkling2Model;
use std::path::PathBuf;
use std::time::Instant;

#[test]
#[ignore = "requires the local Inkling 2 Mini checkpoint"]
fn inkling2_prefill_decode_timing() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var("INKLING2_MODEL_DIR").map_or_else(
        |_| {
            PathBuf::from(
                "/Users/e/.t3/projects/kernel-playground/runs/inkling/omlx-home/models/ink-4bit",
            )
        },
        PathBuf::from,
    );
    let model = Inkling2Model::load(&dir)?;
    let backend = model.backend();
    let tokens: Vec<u32> = (0..512)
        .map(|i| if i % 2 == 0 { 199_998 } else { 200_000 })
        .collect();
    let mut cache = model.new_cache()?;
    let t0 = Instant::now();
    let h = model.forward_hidden_ids(&tokens, &mut cache)?;
    backend.eval(&h)?;
    let prefill = t0.elapsed().as_secs_f64();
    println!(
        "prefill 512: {:.3}s ({:.1} tok/s)",
        prefill,
        512.0 / prefill
    );
    let mut warm = cache.snapshot();
    let warm_logits = model.last_token_logits_tensor(&[220], &mut warm)?;
    backend.eval(&warm_logits)?;
    let mut tok = 220u32;
    let t1 = Instant::now();
    for _ in 0..16 {
        let logits = model.last_token_logits_tensor(&[tok], &mut cache)?;
        backend.eval(&logits)?;
        tok = u32::try_from(backend.argmax_last_token(&logits)?)?;
    }
    let decode = t1.elapsed().as_secs_f64();
    println!(
        "decode 16: {:.3}s ({:.1} tok/s) last={tok}",
        decode,
        16.0 / decode
    );
    let mut warm2 = cache.snapshot();
    let wh = model.forward_hidden_ids(&[220], &mut warm2)?;
    backend.eval(&wh)?;
    let t2 = Instant::now();
    for _ in 0..16 {
        let h = model.forward_hidden_ids(&[220], &mut cache)?;
        backend.eval(&h)?;
    }
    let hd = t2.elapsed().as_secs_f64();
    println!("hidden decode 16: {:.3}s ({:.1} tok/s)", hd, 16.0 / hd);
    Ok(())
}
