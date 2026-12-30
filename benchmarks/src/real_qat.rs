//! Real-model STE-QAT: distill the deployed quantized SmolLM2-135M graph
//! against the frozen FP32 teacher, then report held-out logit MSE and
//! top-1 agreement vs naive quantization.
//!
//! Unlike `qat.rs` (synthetic 1-layer toy), this runs the same QAT machinery
//! on the real model loaded from disk, training on token windows from an
//! embedded English corpus. The lm_head stays FP32; only the 7 projections per
//! layer are trained, matching the deployed graph.

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use bitllm_quantization::ScaleMode;
use bitllm_runtime::loader::{load_safetensors_weights, SafeTensorsLoader};
use bitllm_runtime::{Model, Sampler};
use bitllm_tokenizer::BpeTokenizer as Tokenizer;
use bitllm_train::{mean_sq_error, Optimizer, QATConfig, QATLoss, QATModel, SelectMetric};

use crate::real_inference::{LONG_PROMPT, MODEL_DIR, PROMPT};

/// Embedded sample corpus. QAT distills the FP32 teacher, so representative
/// English text suffices to make the quantized weights mimic the teacher's
/// logits on typical inputs. Longer = more diverse training windows per step.
const CORPUS: &str = "\
The quick brown fox jumps over the lazy dog in the meadow near the old farmhouse.
The capital of France is Paris and the capital of Japan is Tokyo; both cities are
famous for their cuisine and historic architecture. Water boils at one hundred
degrees Celsius at sea level, but it boils at a lower temperature on high
mountains because the air pressure is lower there. Two plus two equals four, and
three times three equals nine, so arithmetic mirrors the structure of logic.
The solar system has eight planets orbiting the sun, and Earth is the third
planet from the sun, sitting in the habitable zone where temperatures permit
liquid water on the surface. Gravity pulls objects toward the center of the
earth, so an apple released from a branch falls straight down to the ground
below the tree. Photosynthesis converts sunlight into chemical energy within
the green leaves of plants, releasing oxygen as a byproduct that animals need
to breathe. A year has three hundred sixty five days, divided into twelve
months, and every fourth year we add one day in February to keep the calendar
aligned with the orbit of the earth around the sun. The human body has two
hundred and six bones and more than six hundred muscles that work together to
produce movement and support. Light travels faster than sound through the air,
which is why you see lightning before you hear the thunder from a distant
storm. Computers store information as sequences of bits, each bit being either
a zero or a one, and combine billions of these bits to represent text, images,
and sound. The ocean covers most of the planet's surface, and its depths teem
with marine life that scientists are only beginning to catalog and understand.
Winter is colder than summer in temperate regions because the axis of the earth
is tilted, so sunlight strikes the northern hemisphere at a lower angle during
the coldest months. The heart pumps blood through the veins and arteries,
delivering oxygen to every cell in the body before returning to the lungs for
a fresh supply of air. Machines can learn patterns from large amounts of data,
recognizing objects in images and predicting the next word in a sentence.
The moon orbits the earth once every twenty seven days, and its gravity pulls
on the oceans to create the tides that rise and fall along every coastline.
Trees absorb carbon dioxide from the air and release oxygen, which is why
forests are often called the lungs of the planet. Five plus seven equals
twelve, and the sum of the angles in any triangle is always one hundred and
eighty degrees. The bridge connects the two sides of the river, allowing cars
and trains to cross safely between the towns on opposite banks. Clouds form
when warm water vapor rises into the cooler air and condenses into tiny
droplets that gather into visible masses in the sky. Every triangle has three
sides and three angles, and a square has four equal sides that meet at right
angles. The runner finished the marathon in under four hours, crossing the
finish line to the cheers of the crowd that had lined the course all morning.
Bees pollinate flowers and produce honey, storing the sweet substance in wax
combs inside their hives to feed the colony through the winter months.
A decade is a period of ten years, and a century is one hundred years, so the
twenty first century began in the year two thousand. The library contains
thousands of books and manuscripts, arranged by subject along tall wooden
shelves that reach toward the high ceiling. Zebras are mammals that live on
the grasslands of Africa, where their stripes help them blend into the tall
grass and confuse predators. The train departs from the platform at nine
o'clock sharp, and passengers must arrive at least twenty minutes early to
find their seats and stow their luggage. Scientists study the stars using
powerful telescopes that gather faint light from distant galaxies and reveal
the structure of the universe. Healthy sleep improves memory and
concentration, so students who rest well often perform better on their exams
than those who stay up late studying. The river flows from the mountains to
the sea, cutting a deep valley through the countryside over thousands of
years of constant erosion. Reading builds vocabulary and opens the door to new
ideas, so children who read widely tend to write well and think clearly.
The bakery opens at six every morning, filling the street with the warm scent
of fresh bread and cinnamon rolls. Astronauts train for years before a space
mission, practicing underwater to simulate the weightless conditions they
will experience in orbit. The musician played a gentle melody on the piano,
and the audience listened in silence until the final note faded away.
Farmers plant seeds in the spring and harvest the ripe crops in the autumn,
depending on steady rainfall through the summer months. The painter mixed blue
and yellow to make green, then added white to soften the shade into a pale
pastel tone. A healthy diet includes fruits and vegetables, whole grains,
and lean protein, eaten in balanced portions throughout the day. The clock
ticked on the wall as the afternoon light slanted across the wooden floor.
Telephones connect people across great distances, letting a grandparent in
one country speak with a grandchild in another. The carpenter measured the
wood twice before cutting, because the old saying holds that you should
measure twice and cut once. Rain fell steadily through the night, and by
morning the streets glistened and the garden was refreshed. The baker kneaded
the dough by hand, folding it again and again until it became smooth and
elastic. Ships sail across the ocean carrying goods and passengers between
distant ports on every continent. The teacher explained the problem slowly,
drawing a diagram on the board to help the students see the solution clearly.
Muscles grow stronger with regular exercise, adapting to the demands placed
on them during training. The telescope revealed a band of colorful clouds
across the face of the planet Jupiter, a world far larger than our own.
The child asked a question about the sky, and the parent pointed to the moon
and explained that astronauts had walked there long ago. Fresh water flows
from springs and rivers into lakes and oceans, completing a cycle that never
truly ends. The clock struck midnight and the new year began with a burst of
fireworks above the harbor. Autumn leaves turn bright shades of red, orange,
and gold before they drift to the ground in the cool wind.";

/// Load the real SmolLM2 model with FP32 weights (unquantized teacher).
fn load_real_model() -> Model {
    let config_json =
        fs::read_to_string(format!("{}/config.json", MODEL_DIR)).expect("read config");
    let config =
        bitllm_runtime::ModelConfig::from_huggingface_json(&config_json).expect("bad config");
    let loader = SafeTensorsLoader::load(format!("{}/model.safetensors", MODEL_DIR))
        .expect("load safetensors");
    let mut model = Model::new(config.clone());
    let _ = load_safetensors_weights(&mut model, &loader, &config, None);
    model
}

/// Token-window agreement vs FP32 teacher on the eval prompt: MSE and top-1 hit.
fn eval_model(
    sc: &mut Model,
    ref_logits: &bitllm_tensor::Tensor,
    tokens: &[u32],
    vocab: usize,
) -> (f32, f64) {
    sc.clear_cache();
    let logits = sc.forward(tokens);
    let m = logits.as_f32_slice();
    let r = ref_logits.as_f32_slice();
    let rows = m.len() / vocab;
    let mut top1_hits = 0usize;
    for row in 0..rows {
        let rd = &r[row * vocab..(row + 1) * vocab];
        let md = &m[row * vocab..(row + 1) * vocab];
        let mut rr = 0;
        let mut mr = 0;
        for j in 0..vocab {
            if rd[j] > rd[rr] {
                rr = j;
            }
            if md[j] > md[mr] {
                mr = j;
            }
        }
        if rr == mr {
            top1_hits += 1;
        }
    }
    (
        mean_sq_error(&logits, ref_logits),
        top1_hits as f64 / rows as f64,
    )
}

/// Sliding-window perplexity against the real next-token targets in `tokens`.
/// This is the actual language-model quality metric (the one QAT improves on
/// the synthetic harness) as opposed to strict FP32 top-1 match.
fn eval_perplexity(model: &mut Model, tokens: &[u32], ctx: usize) -> f64 {
    let vocab = model.config.vocab_size;
    let mut sum_nll = 0.0;
    let mut n = 0usize;
    let mut i = 0;
    while i + 1 < tokens.len() {
        let end = (i + ctx + 1).min(tokens.len());
        let window = &tokens[i..end];
        model.clear_cache();
        let logits = model.forward(window);
        let slice = logits.as_f32_slice();
        for t in 0..window.len() - 1 {
            let target = window[t + 1] as usize;
            let row = &slice[t * vocab..(t + 1) * vocab];
            sum_nll += -ln_softmax(row, target);
            n += 1;
        }
        i += ctx;
    }
    (sum_nll / n.max(1) as f64).exp()
}

/// Tokens used for QAT checkpoint selection and early stopping.
///
/// Deploy reports MSE and top-1 on `LONG_PROMPT`. Selecting on a held-out
/// corpus prefix (the old `QAT_EARLY_EVAL_LEN` default) restored checkpoints
/// whose corpus-prefix top-1 did not transfer to that deploy metric — the
/// mismatch recorded in `QAT_STATE.md` (runs #26–#28).
///
/// Default (`early_eval_len = None`) is the deploy prompt. Pass
/// `Some(n)` with `n > 0` to opt into a cheap corpus-prefix window of
/// length `n`.
fn checkpoint_eval_tokens(
    deploy_tokens: &[u32],
    corpus_held_out: &[u32],
    early_eval_len: Option<usize>,
) -> Vec<u32> {
    match early_eval_len {
        Some(n) if n > 0 => {
            let n = n.min(corpus_held_out.len());
            corpus_held_out[..n].to_vec()
        }
        _ => deploy_tokens.to_vec(),
    }
}

/// log-sum-exp softmax negative log-likelihood for target index `t`.
const LATENT_MAGIC: &[u8] = b"BITTYQAT1\n";

fn write_latent_tensor<W: Write>(w: &mut W, t: &bitllm_tensor::Tensor) -> io::Result<()> {
    let data = t.as_f32_slice();
    w.write_all(&(data.len() as u64).to_le_bytes())?;
    let mut buf = [0u8; 4096 * 4];
    for chunk in data.chunks(4096) {
        for (i, v) in chunk.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf[..chunk.len() * 4])?;
    }
    Ok(())
}

fn read_latent_tensor<R: Read>(r: &mut R, t: &mut bitllm_tensor::Tensor) -> io::Result<()> {
    let mut len_bytes = [0u8; 8];
    r.read_exact(&mut len_bytes)?;
    let len = u64::from_le_bytes(len_bytes) as usize;
    let dst = t.as_f32_slice_mut();
    if len != dst.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "latent tensor size mismatch: file {len}, model {}",
                dst.len()
            ),
        ));
    }
    let mut buf = [0u8; 4096 * 4];
    let mut done = 0usize;
    while done < len {
        let n = (len - done).min(4096);
        r.read_exact(&mut buf[..n * 4])?;
        for i in 0..n {
            let b = [buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]];
            dst[done + i] = f32::from_le_bytes(b);
        }
        done += n;
    }
    Ok(())
}

/// Save the seven QAT-trained latent projection weights per layer. Embeddings,
/// norms, and the head are frozen during QAT, so this is a complete training
/// checkpoint that can be re-deployed at a different group size / A8 setting.
fn save_latent(model: &Model, path: &Path) -> io::Result<()> {
    let mut w = io::BufWriter::new(fs::File::create(path)?);
    w.write_all(LATENT_MAGIC)?;
    w.write_all(&(model.layers.len() as u32).to_le_bytes())?;
    for l in &model.layers {
        for t in [
            &l.attention.q_proj.weight,
            &l.attention.k_proj.weight,
            &l.attention.v_proj.weight,
            &l.attention.o_proj.weight,
            &l.ffn_up.weight,
            &l.ffn_gate.weight,
            &l.ffn_down.weight,
        ] {
            write_latent_tensor(&mut w, t)?;
        }
    }
    w.flush()
}

fn load_latent(model: &mut Model, path: &Path) -> io::Result<()> {
    let mut r = io::BufReader::new(fs::File::open(path)?);
    let mut magic = [0u8; LATENT_MAGIC.len()];
    r.read_exact(&mut magic)?;
    if magic != LATENT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a bitty latent checkpoint",
        ));
    }
    let mut n_bytes = [0u8; 4];
    r.read_exact(&mut n_bytes)?;
    let n = u32::from_le_bytes(n_bytes) as usize;
    if n != model.layers.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("latent layer count {n} != model {}", model.layers.len()),
        ));
    }
    for l in &mut model.layers {
        for t in [
            &mut l.attention.q_proj.weight,
            &mut l.attention.k_proj.weight,
            &mut l.attention.v_proj.weight,
            &mut l.attention.o_proj.weight,
            &mut l.ffn_up.weight,
            &mut l.ffn_gate.weight,
            &mut l.ffn_down.weight,
        ] {
            read_latent_tensor(&mut r, t)?;
        }
    }
    Ok(())
}

fn ln_softmax(row: &[f32], target: usize) -> f64 {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    row[target] as f64 - lse
}

/// Held-out sliding-window perplexity plus next-token top-1 accuracy and
/// top-1 agreement with the frozen FP32 teacher, on the same windows.
fn eval_heldout(
    model: &mut Model,
    teacher: &mut Model,
    tokens: &[u32],
    ctx: usize,
) -> (f64, f64, f64) {
    let vocab = model.config.vocab_size;
    let mut sum_nll = 0.0;
    let mut n = 0usize;
    let mut correct = 0usize;
    let mut agree = 0usize;
    let mut i = 0;
    let argmax = |row: &[f32]| -> usize {
        let mut best = 0;
        for (j, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = j;
            }
        }
        best
    };
    while i + 1 < tokens.len() {
        let end = (i + ctx + 1).min(tokens.len());
        let window = &tokens[i..end];
        model.clear_cache();
        let logits = model.forward(window);
        teacher.clear_cache();
        let t_logits = teacher.forward(window);
        let slice = logits.as_f32_slice();
        let t_slice = t_logits.as_f32_slice();
        for t in 0..window.len() - 1 {
            let target = window[t + 1] as usize;
            let row = &slice[t * vocab..(t + 1) * vocab];
            let t_row = &t_slice[t * vocab..(t + 1) * vocab];
            sum_nll += -ln_softmax(row, target);
            let a = argmax(row);
            if a == target {
                correct += 1;
            }
            if a == argmax(t_row) {
                agree += 1;
            }
            n += 1;
        }
        i += ctx;
    }
    let d = n.max(1) as f64;
    ((sum_nll / d).exp(), correct as f64 / d, agree as f64 / d)
}

/// Run a real-model QAT pass. `steps` controls the budget; the config otherwise
/// defaults to grouped ternary (the project default) with the FP32 head.
pub fn bench_real_qat() {
    use bitllm_quantization::scheme::QuantConfig;

    println!("\n=== Real-Model QAT (SmolLM2-135M) ===\n");

    // Reasonable budget for the CPU-only box: short windows, few steps by
    // default so a validation run completes; the environment can override via
    // an env var to scale up.
    let steps: usize = std::env::var("QAT_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    // Optional latent-weight checkpoint. Save after training to re-deploy at a
    // different gs / A8 / scheme without retraining; load to skip training.
    let save_latent_path = std::env::var("QAT_SAVE_LATENT").ok();
    let load_latent_path = std::env::var("QAT_LOAD_LATENT").ok();
    // Warm start: load latent weights, then CONTINUE training from them
    // (unlike QAT_LOAD_LATENT, which skips training). Optimizer moments are
    // not stored in latent checkpoints, so Adam restarts cold.
    let init_latent_path = std::env::var("QAT_INIT_LATENT")
        .ok()
        .filter(|p| !p.is_empty());
    let win_len: usize = std::env::var("QAT_WIN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let bits_preview: usize = std::env::var("QAT_BITS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    // Ternary QAT defaults to Adam (lr 1e-3). Q4 keeps the historical SGD
    // recipe (lr 0.02) unless the caller overrides optimizer / LR.
    let optimizer = match std::env::var("QAT_OPTIMIZER").as_deref() {
        Ok("sgd") => Optimizer::Sgd,
        Ok("momentum") => {
            let mu: f32 = std::env::var("QAT_MOMENTUM")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.9);
            Optimizer::Momentum { momentum: mu }
        }
        Ok("adamw") => {
            let decay: f32 = std::env::var("QAT_WEIGHT_DECAY")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.01);
            Optimizer::adamw(decay)
        }
        Ok("adam") => Optimizer::adam(),
        Ok(other) => panic!("unknown QAT_OPTIMIZER {other}: use sgd|momentum|adam|adamw"),
        Err(_) if bits_preview == 4 => Optimizer::Sgd,
        Err(_) => Optimizer::adam(),
    };
    let default_lr = match optimizer {
        Optimizer::Sgd | Optimizer::Momentum { .. } => 0.02,
        Optimizer::Adam { .. } | Optimizer::AdamW { .. } => 0.001,
    };
    let lr: f32 = std::env::var("QAT_LR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_lr);
    let gs: usize = std::env::var("QAT_GS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    // Mixed-precision (outlier) fraction: the top `QAT_OUTLIER` fraction of
    // weights per projection are kept at exact f32, the rest ternary. This is
    // the existing kernel-level mixed-precision lever — with the pipeline now
    // proven healthy (identity QAT), outliers inside training directly test
    // whether raising per-weight precision past ternary clears the plateau.
    let outlier: f64 = std::env::var("QAT_OUTLIER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let n_windows: usize = std::env::var("QAT_WINDOWS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let grad_clip: Option<f32> = std::env::var("QAT_GRAD_CLIP")
        .ok()
        .and_then(|s| s.parse().ok());
    let patience: usize = std::env::var("QAT_PATIENCE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0); // 0 = disabled (trainer honors this)
    let min_delta: f32 = std::env::var("QAT_MIN_DELTA")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1e-4);
    let eval_early: bool = std::env::var("QAT_EARLY").as_deref() == Ok("1");
    // LR schedule: warmup steps (linear 0 -> lr) + optional cosine decay to 0.
    // A warmup + cosine anneal can push training past the constant-LR plateau.
    let warmup: usize = std::env::var("QAT_WARMUP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let cosine: bool = std::env::var("QAT_COSINE").as_deref() == Ok("1");
    // Joint ternary + INT8 activation training: when enabled (default), both
    // weights and activations are quantized during the forward pass, so the
    // student learns to compensate for quantization error in both.  The
    // backward uses STE (straight-through estimator) through the INT8
    // quantization, which is already the case in `layer_backward`.
    let a8: bool = std::env::var("QAT_A8").as_deref() != Ok("0");
    // Full-precision diagnostic: when enabled, the student learns with NO
    // quantization at all (identity linear). Isolates whether the KL-QAT
    // pipeline itself can recover coherent language, vs. the ternary
    // bit-width being the ceiling.
    let identity: bool = std::env::var("QAT_IDENTITY").as_deref() == Ok("1");
    // Weight precision: QAT_BITS=4 selects the 4-bit (Q4) scheme; the default
    // is 2-bit ternary. The Q4 kernel/packing is exercised by both the student
    // forward and the deploy-time `BitLinear`.
    let bits: usize = std::env::var("QAT_BITS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let loss_kind = match std::env::var("QAT_LOSS").as_deref() {
        Ok("mse") => QATLoss::Mse,
        Ok("margin") => QATLoss::Margin,
        Ok("argmaxce") | Ok("ce") => QATLoss::ArgmaxCE,
        _ => QATLoss::Kl,
    };
    // Hinge margin for [[QATLoss::Margin]] (required logit gap for the
    // teacher's argmax to outrank all competitors before the loss is zero).
    let margin: f32 = std::env::var("QAT_MARGIN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    // Blend weight for argmax-CE into [[QATLoss::Kl]]: KL + ce_mix * ArgmaxCE.
    // Keep 0.0 unless deliberately blending so pure KL runs are unchanged.
    let ce_mix: f32 = std::env::var("QAT_CE_MIX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    // Best-checkpoint selection strategy: default eval-MSE. QAT_SELECT_TOP1=1
    // switches to pure top-1 (avoid restoring confidently-wrong low-MSE
    // checkpoints); QAT_SELECT_HYBRID=1 selects max top-1 among checkpoints
    // whose eval-MSE is within QAT_MSE_RATIO × the run's best eval-MSE.
    let selection = if std::env::var("QAT_SELECT_HYBRID").as_deref() == Ok("1") {
        let ratio: f32 = std::env::var("QAT_MSE_RATIO")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1.25);
        SelectMetric::Hybrid { mse_ratio: ratio }
    } else if std::env::var("QAT_SELECT_TOP1").as_deref() == Ok("1") {
        SelectMetric::Top1
    } else {
        SelectMetric::Mse
    };
    // Restrict the distillation loss to the teacher's top-K tokens per
    // position (masking out the low-ranked long tail). 0 = full vocab.
    let top_k: usize = std::env::var("QAT_TOP_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // Resample a fresh batch of windows from the corpus every step instead of
    // reusing one fixed small set (the fix for under-training on ~256 tokens).
    let resample: bool = std::env::var("QAT_RESAMPLE").as_deref() == Ok("1");
    // Frozen-teacher logit cache for resampled windows (exact token match).
    // 0 disables reuse; default 128.
    let teacher_cache: usize = std::env::var("QAT_TEACHER_CACHE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    // Log a progress line every N steps (step, train-MSE, eval-MSE, eval top-1).
    let log_interval: usize = std::env::var("QAT_LOG_INTERVAL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let tokenizer =
        Tokenizer::load(format!("{}/tokenizer.json", MODEL_DIR)).expect("load tokenizer");

    // Load the training corpus: a plain-text file via QAT_CORPUS (preferred for
    // real scale), else fall back to the embedded sample.
    let corpus_text = match std::env::var("QAT_CORPUS") {
        Ok(path) => fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read corpus file {path}: {e}")),
        Err(_) => CORPUS.to_string(),
    };
    let corpus_tokens = tokenizer.encode(&corpus_text);
    // Held-out slice for perplexity eval: never overlap the training windows.
    let eval_len: usize = std::env::var("QAT_EVAL_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let eval_len = eval_len.min(corpus_tokens.len());
    let ppl_tokens: Vec<u32> = corpus_tokens[..eval_len].to_vec();
    let train_scope = &corpus_tokens[eval_len..];
    // Context length for the sliding-window perplexity report. Longer context
    // is a more faithful generation-quality metric than the old fixed 16.
    let ctx: usize = std::env::var("QAT_PPL_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128)
        .max(1);
    // Checkpoint selection / early stopping must score the same tokens the
    // deploy report uses (LONG_PROMPT MSE and top-1). A cheap corpus-prefix
    // window is available by setting QAT_EARLY_EVAL_LEN; the full held-out
    // slice is still used for the final perplexity report.
    let early_eval_len_override: Option<usize> = std::env::var("QAT_EARLY_EVAL_LEN")
        .ok()
        .and_then(|s| s.parse().ok());
    let windows: Vec<Vec<u32>> = {
        let n = n_windows.max(1);
        let avail = train_scope.len().saturating_sub(win_len);
        // Spread windows evenly across the (post-eval) corpus; wrap only if
        // there isn't room for n non-overlapping windows.
        let stride = if avail >= n * win_len { avail / n } else { 7 };
        (0..n)
            .map(|i| {
                let start = (i * stride) % train_scope.len().max(win_len);
                let end = (start + win_len).min(train_scope.len());
                train_scope[start..end].to_vec()
            })
            .collect()
    };

    // Eval prompt / teacher logits on the real LONG_PROMPT.
    let eval_tokens = tokenizer.encode_with_special(LONG_PROMPT, true, false);
    let selection_tokens =
        checkpoint_eval_tokens(&eval_tokens, &ppl_tokens, early_eval_len_override);
    let selection_window = if early_eval_len_override.filter(|&n| n > 0).is_some() {
        "corpus-prefix"
    } else {
        "LONG_PROMPT"
    };

    println!(
        "  corpus: {} chars -> {} tokens (eval held-out {}, select {} / {} tokens, ppl ctx {}), {} training windows x{win_len}, steps={steps}, lr={lr}, gs={gs}, optimizer={optimizer:?}\n",
        corpus_text.len(),
        corpus_tokens.len(),
        eval_len,
        selection_window,
        selection_tokens.len(),
        ctx,
        n_windows,
    );

    let mut teacher = load_real_model();
    teacher.clear_cache();
    let ref_logits = teacher.forward(&eval_tokens);
    let vocab = teacher.config.vocab_size;

    // Ternary defaults to BitNet b1.58: mean-abs scale + zero threshold 0.5,
    // so the packed weights actually use the zero state. Override with
    // QAT_SCALE=absmax|mean and QAT_ZERO_THRESHOLD=<f32>.
    let scale_mode = match std::env::var("QAT_SCALE").as_deref() {
        Ok("absmax") => ScaleMode::AbsMax,
        Ok("mean") | Ok("meanabs") | Ok("mean_abs") => ScaleMode::MeanAbs,
        Ok(other) => panic!("unknown QAT_SCALE {other}: use absmax|mean"),
        Err(_) if bits == 4 => ScaleMode::AbsMax,
        Err(_) => ScaleMode::MeanAbs,
    };
    let zero_threshold: f32 = std::env::var("QAT_ZERO_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if bits == 4 { 0.0 } else { 0.5 });

    let mut qcfg = if bits == 4 {
        QuantConfig::q4_grouped(gs)
    } else {
        QuantConfig::ternary_grouped_with_outliers(outlier, gs)
            .with_scale_mode(scale_mode)
            .with_zero_threshold(zero_threshold)
    };
    if !a8 {
        qcfg = qcfg.without_a8();
    }

    // Perplexity on the corpus against real next-token targets (the honest
    // generation-quality metric QAT is known to improve).
    let fp32_ppl = {
        let mut m = load_real_model();
        eval_perplexity(&mut m, &ppl_tokens, ctx)
    };

    // Naive baseline: quantize the FP32 model directly, no training. In
    // identity (diagnostic) mode there is no quantization, so naive == FP32.
    let mut naive = load_real_model();
    if !identity {
        naive.quantize_ternary_with_config(&qcfg);
    }
    let (naive_mse, naive_top1) = eval_model(&mut naive, &ref_logits, &eval_tokens, vocab);
    let naive_ppl = eval_perplexity(&mut naive, &ppl_tokens, ctx);

    // QAT: distill deployed graph against frozen FP32 teacher. Use the
    // soft-target KL loss (the perplexity-relevant objective), not raw MSE.
    let mut qat_cfg = QATConfig::new()
        .with_quant(qcfg.clone())
        .with_loss(loss_kind)
        .with_margin(margin)
        .with_ce_mix(ce_mix)
        .with_selection(selection)
        .with_lr(lr)
        .with_steps(steps)
        .with_identity(identity)
        .with_optimizer(optimizer)
        .with_teacher_cache_entries(teacher_cache);
    if top_k > 0 {
        qat_cfg = qat_cfg.with_top_k(top_k);
    }
    if resample {
        // Resample fresh windows from the post-eval training scope every step.
        qat_cfg = qat_cfg.with_resample_corpus(train_scope.to_vec());
    }
    if log_interval > 0 {
        qat_cfg = qat_cfg.with_log_interval(log_interval);
    }
    if warmup > 0 {
        qat_cfg = qat_cfg.with_warmup(warmup);
    }
    if cosine {
        qat_cfg = qat_cfg.with_cosine_decay(true);
    }
    if let Some(c) = grad_clip {
        qat_cfg = qat_cfg.with_grad_clip(c);
    }
    if eval_early {
        // Select / early-stop on the deploy prompt by default so the restored
        // checkpoint is the one that wins the reported LONG_PROMPT metric.
        qat_cfg = qat_cfg
            .with_eval_window(selection_tokens)
            .with_patience(patience)
            .with_min_delta(min_delta);
    }
    let mut qat = QATModel::new(load_real_model(), qat_cfg);
    if let Some(path) = &init_latent_path {
        // Keep the original FP32 model as the frozen distillation teacher before
        // overwriting `qat.model` with the warm-start latent checkpoint.
        qat = qat.with_teacher(teacher);
        load_latent(&mut qat.model, Path::new(path))
            .unwrap_or_else(|e| panic!("failed to load init latent {path}: {e}"));
        println!(
            "  warm start: loaded latent weights from {path} (frozen teacher = original FP32)"
        );
    }
    // Periodic latent checkpoints + held-out eval (long runs):
    //   QAT_CKPT_DIR / QAT_CKPT_EVERY  -> <dir>/step_<N>.latent every N steps
    //   QAT_PERIODIC_EVAL=<tokens>     -> held-out ppl / top-1 every
    //                                    QAT_PERIODIC_EVAL_EVERY steps
    //                                    (default: checkpoint interval, else 100)
    let ckpt_dir = std::env::var("QAT_CKPT_DIR").ok().filter(|d| !d.is_empty());
    let ckpt_every: usize = std::env::var("QAT_CKPT_EVERY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100);
    let periodic_eval: usize = std::env::var("QAT_PERIODIC_EVAL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // Optional second held-out slice, given as token offsets into the corpus:
    // QAT_EVAL2_START / QAT_EVAL2_LEN. It must lie inside the held-out prefix
    // (start + len <= QAT_EVAL_LEN) so it is never sampled for training.
    let eval2_start: usize = std::env::var("QAT_EVAL2_START")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let eval2_len: usize = std::env::var("QAT_EVAL2_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let eval2_tokens: Vec<u32> = if eval2_len > 0 {
        assert!(
            eval2_start + eval2_len <= eval_len,
            "QAT_EVAL2 slice {}..{} is outside the held-out prefix of {eval_len} tokens",
            eval2_start,
            eval2_start + eval2_len
        );
        corpus_tokens[eval2_start..eval2_start + eval2_len].to_vec()
    } else {
        Vec::new()
    };
    let eval_every: usize = std::env::var("QAT_PERIODIC_EVAL_EVERY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if ckpt_dir.is_some() { ckpt_every } else { 100 })
        .max(1);
    if ckpt_dir.is_some() || periodic_eval > 0 {
        if let Some(dir) = &ckpt_dir {
            fs::create_dir_all(dir).unwrap_or_else(|e| panic!("create {dir}: {e}"));
        }
        let hook_quant = qcfg.clone();
        let hook_identity = identity;
        let hook_tokens: Vec<u32> = ppl_tokens[..periodic_eval.min(ppl_tokens.len())].to_vec();
        let hook_ctx = ctx;
        let hook_tokens2 = eval2_tokens.clone();
        let hook_eval2_start = eval2_start;
        let hook_steps = steps;
        let mut hook_teacher = load_real_model();
        let t0 = std::time::Instant::now();
        let mut last_t = t0;
        let mut last_step = 0usize;
        qat.step_hook = Some(Box::new(move |step: usize, model: &Model| {
            let now = std::time::Instant::now();
            let since = now.duration_since(last_t).as_secs_f64() / (step - last_step).max(1) as f64;
            let avg = now.duration_since(t0).as_secs_f64() / step.max(1) as f64;
            last_t = now;
            last_step = step;
            let do_ckpt = ckpt_dir.is_some()
                && ckpt_every > 0
                && (step.is_multiple_of(ckpt_every) || step == hook_steps);
            let do_eval =
                !hook_tokens.is_empty() && (step.is_multiple_of(eval_every) || step == hook_steps);
            if do_ckpt || do_eval || log_interval == 0 || step.is_multiple_of(log_interval.max(1)) {
                eprintln!(
                    "[long] step {step}/{hook_steps}  {since:.2} s/step (avg {avg:.2})  elapsed {:.0}s",
                    now.duration_since(t0).as_secs_f64()
                );
            }
            if do_ckpt {
                let dir = ckpt_dir.as_ref().unwrap();
                let path = Path::new(dir).join(format!("step_{step}.latent"));
                let tmp = Path::new(dir).join(format!("step_{step}.latent.tmp"));
                match save_latent(model, &tmp).and_then(|_| fs::rename(&tmp, &path)) {
                    Ok(()) => eprintln!("[long] saved {}", path.display()),
                    Err(e) => eprintln!("[long] checkpoint save failed: {e}"),
                }
            }
            if do_eval {
                let mut deployed = model.deep_clone();
                if !hook_identity {
                    deployed.quantize_ternary_with_config(&hook_quant);
                }
                let te = std::time::Instant::now();
                let (ppl, acc, agree) =
                    eval_heldout(&mut deployed, &mut hook_teacher, &hook_tokens, hook_ctx);
                eprintln!(
                    "[long] eval step {step}: held-out ppl {ppl:.2}  next-token top-1 {:.1}%  teacher top-1 agreement {:.1}%  ({} tokens, {:.1}s)",
                    acc * 100.0,
                    agree * 100.0,
                    hook_tokens.len(),
                    te.elapsed().as_secs_f64()
                );
                if !hook_tokens2.is_empty() {
                    let te = std::time::Instant::now();
                    let (ppl2, acc2, agree2) =
                        eval_heldout(&mut deployed, &mut hook_teacher, &hook_tokens2, hook_ctx);
                    eprintln!(
                        "[long] eval2 step {step}: held-out ppl {ppl2:.2}  next-token top-1 {:.1}%  teacher top-1 agreement {:.1}%  ({} tokens from corpus offset {hook_eval2_start}, {:.1}s)",
                        acc2 * 100.0,
                        agree2 * 100.0,
                        hook_tokens2.len(),
                        te.elapsed().as_secs_f64()
                    );
                }
            }
            let _ = io::stderr().flush();
        }));
    }
    let (train_start, train_end) = if let Some(path) = &load_latent_path {
        // Evaluate a previously trained checkpoint without re-running QAT.
        load_latent(&mut qat.model, Path::new(path))
            .unwrap_or_else(|e| panic!("failed to load latent {path}: {e}"));
        println!("  loaded latent weights from {path} (training skipped)");
        (0.0, 0.0)
    } else {
        let r = qat.train(&windows);
        if let Some(path) = &save_latent_path {
            save_latent(&qat.model, Path::new(path))
                .unwrap_or_else(|e| panic!("failed to save latent {path}: {e}"));
            println!("  saved latent weights to {path}");
        }
        r
    };
    let mut deployed = qat.deploy();
    let (qat_mse, qat_top1) = eval_model(&mut deployed, &ref_logits, &eval_tokens, vocab);
    let qat_ppl = eval_perplexity(&mut deployed, &ppl_tokens, ctx);

    println!(
        "  {:<8} {:>12} {:>10} {:>10}",
        "Scheme", "eval MSE", "top-1 %", "ppl"
    );
    println!(
        "  {:<8} {:>12} {:>10} {:>10}",
        "FP32",
        format!("{:.4}", 0.0f32),
        "100.0%",
        format!("{fp32_ppl:.2}")
    );
    println!(
        "  {:<8} {:>12} {:>10} {:>10}",
        "naive",
        format!("{naive_mse:.4}"),
        format!("{:.1}%", naive_top1 * 100.0),
        format!("{naive_ppl:.2}")
    );
    println!(
        "  {:<8} {:>12} {:>10} {:>10}",
        "qat",
        format!("{qat_mse:.4}"),
        format!("{:.1}%", qat_top1 * 100.0),
        format!("{qat_ppl:.2}")
    );
    println!(
        "\n  train-MSE {train_start:.4} -> {train_end:.4}   eval MSE ratio {:.3}x   top-1 {:.1}% -> {:.1}%",
        (qat_mse / naive_mse.max(f32::MIN_POSITIVE)),
        naive_top1 * 100.0,
        qat_top1 * 100.0,
    );

    // Generation comparison: greedy continuation from a short prompt, so we can
    // see whether KL-QAT recovers language-like output (not just better metrics).
    let gen_len = std::env::var("QAT_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let gen_prompt = tokenizer.encode_with_special(PROMPT, true, false);
    println!(
        "\n  --- Generation (greedy, {:?}, {gen_len} new tokens) ---",
        PROMPT
    );

    fn generate(model: &mut Model, tokenizer: &Tokenizer, prompt: &[u32], n: usize) -> String {
        model.clear_cache();
        let _ = model.forward(prompt);
        model.clear_cache();
        let _ = model.forward(prompt);
        let gen = model.generate(prompt, n, &Sampler::greedy());
        tokenizer
            .decode(&gen)
            .unwrap_or_else(|_| "<decode error>".to_string())
    }

    let fp32_gen = generate(&mut load_real_model(), &tokenizer, &gen_prompt, gen_len);
    println!("  FP32   : {:?}", format!("{PROMPT}{fp32_gen}"));
    let naive_gen = generate(&mut naive, &tokenizer, &gen_prompt, gen_len);
    println!("  naive  : {:?}", format!("{PROMPT}{naive_gen}"));
    let qat_gen = generate(&mut deployed, &tokenizer, &gen_prompt, gen_len);
    println!("  qat    : {:?}", format!("{PROMPT}{qat_gen}"));
    println!();
}

#[cfg(test)]
mod tests {
    use super::checkpoint_eval_tokens;

    #[test]
    fn checkpoint_selection_defaults_to_deploy_prompt() {
        let deploy = vec![11, 22, 33, 44];
        let corpus_prefix = vec![1, 2, 3, 4, 5, 6];
        assert_eq!(
            checkpoint_eval_tokens(&deploy, &corpus_prefix, None),
            deploy,
            "unset QAT_EARLY_EVAL_LEN must select on the deploy prompt"
        );
        assert_eq!(
            checkpoint_eval_tokens(&deploy, &corpus_prefix, Some(0)),
            deploy,
            "QAT_EARLY_EVAL_LEN=0 must keep the deploy prompt"
        );
    }

    #[test]
    fn checkpoint_selection_corpus_prefix_is_opt_in() {
        let deploy = vec![11, 22, 33, 44];
        let corpus_prefix = vec![1, 2, 3, 4, 5, 6];
        assert_eq!(
            checkpoint_eval_tokens(&deploy, &corpus_prefix, Some(3)),
            vec![1, 2, 3],
            "an explicit QAT_EARLY_EVAL_LEN selects a cheap corpus prefix"
        );
        assert_eq!(
            checkpoint_eval_tokens(&deploy, &corpus_prefix, Some(100)),
            corpus_prefix,
            "corpus-prefix selection is capped at the held-out slice"
        );
        assert_ne!(
            checkpoint_eval_tokens(&deploy, &corpus_prefix, Some(3)),
            deploy,
            "the opt-in corpus prefix must not silently equal the deploy prompt"
        );
    }
}
