//! Strongly-typed model configuration and mixed-precision quantization resolution.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use oxil_backend::LayerIdx;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ModelError;
use crate::fitq::OqhConfig;
use crate::vision_config::{VisionConfig, VisionSpecialTokens};

/// Attention mechanism used by a single layer in a hybrid model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    /// Gated `DeltaNet` / linear-attention recurrent layer (`O(1)` state).
    LinearAttention,
    /// Softmax full-attention layer (GQA / QSA with token-addressable KV cache).
    #[serde(alias = "qwen_sparse_attention")]
    FullAttention,
}

/// Affine or block quantization parameters for a tensor or model default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationSpec {
    /// Bit-width per weight (e.g., 4, 6, 8).
    pub bits: u8,
    /// Quantization group size (e.g., 32 or 64).
    pub group_size: u16,
    /// Quantization mode string (e.g., `"affine"`, `"mxfp4"`, `"mxfp8"`).
    #[serde(default = "default_quant_mode")]
    pub mode: String,
}

fn default_quant_mode() -> String {
    "affine".to_owned()
}

/// Global quantization defaults plus per-tensor mixed-precision overrides (such as oQ4e).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantizationMap {
    /// Model-wide fallback quantization.
    pub default: Option<QuantizationSpec>,
    /// Per-tensor overrides keyed by normalized parameter path.
    pub overrides: HashMap<String, QuantizationSpec>,
}

impl QuantizationMap {
    /// Resolves quantization settings for a tensor, checking both raw and
    /// `language_model.`-stripped keys for VLM checkpoints.
    #[must_use]
    pub fn resolve(&self, tensor_key: &str) -> Option<&QuantizationSpec> {
        if let Some(spec) = self.overrides.get(tensor_key) {
            return Some(spec);
        }
        if let Some(stripped) = tensor_key.strip_prefix("language_model.")
            && let Some(spec) = self.overrides.get(stripped)
        {
            return Some(spec);
        }
        let prefixed = format!("language_model.{tensor_key}");
        if let Some(spec) = self.overrides.get(&prefixed) {
            return Some(spec);
        }
        self.default.as_ref()
    }

    /// Estimates the effective quantization bit-width of the model's bulk memory tables
    /// (`ngram_embedding` PLE shards and MoE `switch_mlp` experts), ignoring high-precision
    /// overrides on small attention/GDN projections (like `oQ4e-mtp`'s 8-bit attention weights).
    #[must_use]
    pub fn effective_bulk_bits(&self) -> Option<u8> {
        let mut bulk_max: Option<u8> = None;
        for (key, spec) in &self.overrides {
            if key.contains("ngram_embedding") || key.contains("switch_mlp") {
                bulk_max = Some(bulk_max.map_or(spec.bits, |m| m.max(spec.bits)));
            }
        }
        bulk_max.or_else(|| self.default.as_ref().map(|q| q.bits))
    }

    fn from_value(root: &Value) -> Self {
        let Some(obj) = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
            .and_then(Value::as_object)
        else {
            return Self::default();
        };

        let default = serde_json::from_value::<QuantizationSpec>(Value::Object(obj.clone())).ok();
        let mut overrides = HashMap::new();
        for (key, val) in obj {
            if val.is_object()
                && let Ok(spec) = serde_json::from_value::<QuantizationSpec>(val.clone())
            {
                overrides.insert(key.clone(), spec);
            }
        }
        Self { default, overrides }
    }
}

/// Rotary position embedding parameters embedded in `text_config.rope_parameters`.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    /// Base frequency `rope_theta` (e.g., `10_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Fraction of `head_dim` rotated by `RoPE`.
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// Interleaved 3D `M-RoPE` half-dim allocations `[T, H, W]` (e.g., `[11, 11, 10]`).
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
}

fn default_mrope_section() -> [usize; 3] {
    [11, 11, 10]
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
            mrope_section: default_mrope_section(),
        }
    }
}

/// Text backbone configuration for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`).
#[derive(Debug, Clone, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct Qwen4MoeTextConfig {
    /// Hidden representation width.
    pub hidden_size: usize,
    /// Total number of decoder layers.
    pub num_hidden_layers: usize,
    /// Per-layer kind (`linear_attention` vs `full_attention`).
    pub layer_types: Vec<LayerKind>,
    /// Number of query attention heads on full-attention layers.
    pub num_attention_heads: usize,
    /// Number of key/value heads on full-attention layers.
    pub num_key_value_heads: usize,
    /// Dimension of each full-attention head.
    pub head_dim: usize,
    /// Fraction of `head_dim` rotated by `RoPE` (e.g., 0.25 -> 64 dims).
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// Detailed rotary embedding parameters.
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    /// `RMSNorm` epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Total number of routed `MoE` experts.
    pub num_experts: usize,
    /// Number of active experts selected per token.
    pub num_experts_per_tok: usize,
    /// Whether top-k router probabilities are renormalized to sum to 1.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Number of Hyper-Connection streams (`hc_count`).
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    /// Sparse attention indexer token budget (`indexer_budget`).
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: usize,
    /// QSA indexer query head count (`indexer_n_heads`).
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: usize,
    /// QSA indexer per-head dimension (`indexer_head_dim`).
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: usize,
    /// QSA block compression ratio (`indexer_compress_ratio`, e.g., 4).
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: usize,
    /// Maximum supported context window length.
    pub max_position_embeddings: usize,
    /// One-based layer IDs carrying a Per-Layer Embedding (PLE) n-gram table.
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    /// Dimension of the PLE n-gram embedding output.
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    /// PLE depthwise `conv1d` kernel size.
    #[serde(default = "default_conv_kernel")]
    pub ple_conv_kernel_size: usize,
    /// PLE n-gram order (`ngram_size`, e.g., 3 for bigrams + trigrams).
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    /// Number of n-gram hash heads per order (`heads_per_ngram`).
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    /// Number of shards splitting the PLE n-gram embedding table.
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    /// Base vocabulary size for deterministic PLE per-head prime sizing.
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    /// Deterministic seed used to derive PLE n-gram hash multipliers.
    #[serde(default = "default_ple_seed")]
    pub seed: u64,
    /// EOS token ID used for PLE segment resets.
    #[serde(default)]
    pub eos_token_id: Option<Value>,
    /// Activation used in `GatedDeltaNet` output norm (`"sigmoid"` or `"silu"`).
    #[serde(default = "default_output_gate")]
    pub output_gate_type: String,
    /// Number of linear-attention key heads.
    pub linear_num_key_heads: usize,
    /// Number of linear-attention value heads.
    pub linear_num_value_heads: usize,
    /// Dimension per linear-attention key head.
    pub linear_key_head_dim: usize,
    /// Dimension per linear-attention value head.
    pub linear_value_head_dim: usize,
    /// Depthwise conv1d kernel size inside `GatedDeltaNet` layers.
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
}

fn default_partial_rotary() -> f32 {
    0.25
}
fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_true() -> bool {
    true
}
fn default_hc_count() -> usize {
    4
}
fn default_conv_kernel() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_ngram_vocab_size_base() -> usize {
    20_000_000
}
fn default_ple_seed() -> u64 {
    1234
}
fn default_output_gate() -> String {
    "sigmoid".to_owned()
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_n_heads() -> usize {
    4
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_compress_ratio() -> usize {
    4
}

impl Qwen4MoeTextConfig {
    /// Returns the layer kind at `index`, if within bounds.
    #[must_use]
    pub fn layer_kind(&self, index: LayerIdx) -> Option<LayerKind> {
        self.layer_types.get(index.0).copied()
    }

    /// Number of `GatedDeltaNet` (`linear_attention`) layers.
    #[must_use]
    pub fn linear_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count()
    }

    /// Number of full softmax attention layers.
    #[must_use]
    pub fn full_attention_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::FullAttention)
            .count()
    }

    /// Number of dimensions rotated by `RoPE` on each full-attention head.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn rotary_dim(&self) -> usize {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        (self.head_dim as f32 * factor).round() as usize
    }

    /// Primary EOS token ID used by PLE segment resets.
    #[must_use]
    pub fn primary_eos_token_id(&self) -> i64 {
        match &self.eos_token_id {
            Some(Value::Number(n)) => n.as_i64().unwrap_or(248_044),
            Some(Value::Array(arr)) => arr.first().and_then(Value::as_i64).unwrap_or(248_044),
            _ => 248_044,
        }
    }
}

/// Loop-core schedule for Inkling 2 Mini (`inkling2_loop`).
#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2LoopCoreConfig {
    /// First core layer index (must align with an attention-residual block).
    pub core_start: usize,
    /// Exclusive end core layer index.
    pub core_end: usize,
    /// Number of passes over the core layers.
    pub num_passes: usize,
    /// Rank of the per-sublayer message gate controllers.
    pub gate_rank: usize,
    /// Variable-loop scheduling is unsupported by this backend.
    #[serde(default)]
    pub is_varloop: bool,
}

/// Text backbone configuration for Inkling 2 (`inkling2_loop` / `inkling2`).
#[derive(Debug, Clone, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct Inkling2LoopConfig {
    /// Text `model_type` from `text_config` (e.g. `inkling2_loop_text`).
    #[serde(default = "default_inkling_text_type")]
    pub model_type: String,
    /// Hidden representation width.
    pub hidden_size: usize,
    /// Number of distinct decoder layers.
    pub num_hidden_layers: usize,
    /// Padded vocabulary size (`lm_head` rows).
    pub vocab_size: usize,
    /// Unpadded vocabulary size after the final logit slice.
    #[serde(default)]
    pub unpadded_vocab_size: Option<usize>,
    /// `RMSNorm` epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Maximum supported context length.
    #[serde(
        default = "default_inkling_max_pos",
        alias = "model_max_length",
        alias = "max_position_embeddings"
    )]
    pub max_position_embeddings: usize,
    /// Query head count on full-attention layers.
    pub num_attention_heads: usize,
    /// KV head count on full-attention layers.
    pub num_key_value_heads: usize,
    /// Head dimension on full-attention layers.
    pub head_dim: usize,
    /// Query head count on sliding-window layers.
    pub swa_num_attention_heads: usize,
    /// KV head count on sliding-window layers.
    pub swa_num_key_value_heads: usize,
    /// Head dimension on sliding-window layers.
    pub swa_head_dim: usize,
    /// Sliding attention window size.
    pub sliding_window_size: usize,
    /// Explicit sliding layer indices (`local_layer_ids`).
    #[serde(default)]
    pub local_layer_ids: Option<Vec<usize>>,
    /// Optional per-layer attention kind list (`hybrid_sliding` / full).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Relative-position feature dimension.
    pub d_rel: usize,
    /// Relative-position bias extent (maximum backward distance).
    pub rel_extent: usize,
    /// Log-scaling position floor (`None` disables full-layer log scaling).
    #[serde(default)]
    pub log_scaling_n_floor: Option<usize>,
    /// Log-scaling coefficient.
    #[serde(default = "default_inkling_log_alpha")]
    pub log_scaling_alpha: f32,
    /// Depthwise short-convolution kernel size (four taps on Mini).
    #[serde(default = "default_conv_kernel", alias = "conv_kernel_size")]
    pub sconv_kernel_size: usize,
    /// Routed expert intermediate width.
    #[serde(alias = "moe_intermediate_size")]
    pub intermediate_size: usize,
    /// Number of routed experts.
    pub n_routed_experts: usize,
    /// Routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Shared experts (unsupported; must be zero).
    #[serde(default)]
    pub n_shared_experts: usize,
    /// Router weight scale applied after top-k normalization.
    pub route_scale: f32,
    /// Query/key L2 clip threshold.
    pub qk_l2_clip_threshold: f32,
    /// Relative-state L2 clip threshold.
    pub rel_l2_clip_threshold: f32,
    /// Attention-residual block size.
    pub n_layers_per_attn_res_block: usize,
    /// Whether attention residuals mix normalized values.
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,
    /// Whether attention values use weightless RMS normalization.
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    /// Gate softcap in routed-expert SwiGLU.
    pub mlp_gate_softcap: f32,
    /// Up softcap in routed-expert SwiGLU.
    pub mlp_up_softcap: f32,
    /// Final logit softcap (`tanh(x / cap) * cap`).
    pub final_logit_softcapping: f32,
    /// Optional query/out projection biases (unsupported when true).
    #[serde(default)]
    pub q_bias: bool,
    /// Optional output projection bias (unsupported when true).
    #[serde(default)]
    pub o_bias: bool,
    /// Loop-core schedule.
    #[serde(default)]
    pub loop_config: Option<Inkling2LoopCoreConfig>,
    /// Optional flat loop-pass alias (`loop_num_passes`).
    #[serde(default, rename = "loop_num_passes")]
    pub loop_num_passes: Option<usize>,
}

fn default_inkling_text_type() -> String {
    "inkling2_loop_text".to_owned()
}

fn default_inkling_max_pos() -> usize {
    1_048_576
}

fn default_inkling_log_alpha() -> f32 {
    0.1
}

impl Inkling2LoopConfig {
    /// Validates structural invariants of the parsed checkpoint configuration.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.vocab_size == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.swa_num_attention_heads == 0
            || self.swa_num_key_value_heads == 0
            || self.swa_head_dim == 0
            || self.sliding_window_size == 0
            || self.d_rel == 0
            || self.rel_extent == 0
            || self.sconv_kernel_size == 0
            || self.intermediate_size == 0
            || self.n_routed_experts == 0
            || self.n_layers_per_attn_res_block == 0
        {
            return Err("Inkling 2 dimensions must be positive".into());
        }
        if self.q_bias || self.o_bias {
            return Err("Inkling 2 query/output projection biases are unsupported".into());
        }
        if !self.attn_res_normalize_values || !self.use_value_norm_no_gamma {
            return Err(
                "Inkling 2 requires attn_res_normalize_values and use_value_norm_no_gamma".into(),
            );
        }
        if self.log_scaling_n_floor == Some(0) {
            return Err("Inkling 2 log_scaling_n_floor must be positive".into());
        }
        if self.n_shared_experts != 0 {
            return Err("Inkling 2 shared experts are unsupported".into());
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
            || !self
                .swa_num_attention_heads
                .is_multiple_of(self.swa_num_key_value_heads)
        {
            return Err("Inkling 2 query heads must be a multiple of KV heads".into());
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.n_routed_experts {
            return Err("Inkling 2 num_experts_per_tok out of range".into());
        }
        if let Some(unpadded) = self.unpadded_vocab_size
            && unpadded > self.vocab_size
        {
            return Err("Inkling 2 unpadded_vocab_size exceeds vocab_size".into());
        }
        if let Some(local) = &self.local_layer_ids {
            let mut seen = vec![false; self.num_hidden_layers];
            for &idx in local {
                if idx >= self.num_hidden_layers || seen[idx] {
                    return Err("Inkling 2 local_layer_ids out of range or duplicated".into());
                }
                seen[idx] = true;
            }
        }
        if let Some(types) = &self.layer_types
            && types.len() != self.num_hidden_layers
        {
            return Err("Inkling 2 layer_types length must match num_hidden_layers".into());
        }
        let Some(loop_cfg) = &self.loop_config else {
            return Err("Inkling 2 loop_config is required".into());
        };
        let block = self.n_layers_per_attn_res_block;
        if loop_cfg.core_start == 0
            || loop_cfg.core_start >= loop_cfg.core_end
            || loop_cfg.core_end > self.num_hidden_layers
            || !loop_cfg.core_start.is_multiple_of(block)
            || !loop_cfg.core_end.is_multiple_of(block)
            || loop_cfg.num_passes == 0
            || loop_cfg.gate_rank == 0
            || loop_cfg.is_varloop
        {
            return Err("unsupported Inkling 2 loop_config".into());
        }
        if let Some(flat) = self.loop_num_passes
            && flat != loop_cfg.num_passes
        {
            return Err("Inkling 2 loop_num_passes disagrees with loop_config.num_passes".into());
        }
        Ok(())
    }

    /// Returns `true` when `index` uses sliding-window attention.
    #[must_use]
    pub fn layer_is_sliding(&self, index: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types.get(index).is_some_and(|t| t == "hybrid_sliding");
        }
        if let Some(local) = &self.local_layer_ids {
            return local.contains(&index);
        }
        !(index + 1).is_multiple_of(6)
    }

    /// Execution schedule of layer visits (`(layer_index, loop_pass)`).
    #[must_use]
    pub fn layer_schedule(&self) -> Vec<(usize, usize)> {
        let Some(loop_cfg) = &self.loop_config else {
            return (0..self.num_hidden_layers).map(|i| (i, 0)).collect();
        };
        let mut out = Vec::new();
        for i in 0..loop_cfg.core_start {
            out.push((i, 0));
        }
        for pass in 0..loop_cfg.num_passes {
            for i in loop_cfg.core_start..loop_cfg.core_end {
                out.push((i, pass));
            }
        }
        for i in loop_cfg.core_end..self.num_hidden_layers {
            out.push((i, 0));
        }
        out
    }

    /// Number of layer visits including loop repeats.
    #[must_use]
    pub fn num_visits(&self) -> usize {
        self.layer_schedule().len()
    }

    /// Unpadded vocabulary size used for the final logit slice.
    #[must_use]
    pub fn output_vocab_size(&self) -> usize {
        self.unpadded_vocab_size.unwrap_or(self.vocab_size)
    }

    /// Returns `true` when this configuration matches Inkling 2 Mini dimensions.
    #[must_use]
    pub fn is_mini(&self) -> bool {
        let Some(loop_cfg) = &self.loop_config else {
            return false;
        };
        self.hidden_size == 2304
            && self.num_hidden_layers == 24
            && self.vocab_size == 201_024
            && self.output_vocab_size() == 200_058
            && self.num_attention_heads == 24
            && self.num_key_value_heads == 8
            && self.head_dim == 128
            && self.swa_num_attention_heads == 24
            && self.swa_num_key_value_heads == 8
            && self.swa_head_dim == 128
            && self.sliding_window_size == 1024
            && self.d_rel == 16
            && self.rel_extent == 1024
            && self.log_scaling_n_floor == Some(8192)
            && self.sconv_kernel_size == 4
            && self.intermediate_size == 1152
            && self.n_routed_experts == 128
            && self.num_experts_per_tok == 8
            && self.n_layers_per_attn_res_block == 6
            && loop_cfg.core_start == 6
            && loop_cfg.core_end == 18
            && loop_cfg.num_passes == 3
            && loop_cfg.gate_rank == 64
    }
}

/// Supported model architectures parsed from an MLX checkpoint directory.
#[derive(Debug, Clone)]
pub enum ModelArchitecture {
    /// Qwen4 hybrid `GatedDeltaNet` + QSA + `MoE` checkpoint (`qwen4_moe`).
    Qwen4Moe(Box<Qwen4MoeTextConfig>),
    /// Inkling 2 looped text checkpoint (`inkling2_loop`).
    Inkling2Loop(Box<Inkling2LoopConfig>),
    /// Unrecognized architecture preserved with its raw `model_type`.
    Unsupported {
        /// Value of `model_type` in `config.json`.
        model_type: String,
    },
}

/// Parsed model metadata and quantization map loaded from a model directory.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Normalized model identifier (typically directory name).
    pub model_id: String,
    /// Parsed architecture parameters.
    pub architecture: ModelArchitecture,
    /// Global and per-tensor mixed-precision quantization parameters.
    pub quantization: QuantizationMap,
    /// Optional `oQh` format v2 trellis tensor metadata (`config.json["omlx_oqh"]`).
    pub oqh: Option<OqhConfig>,
    /// Optional Vision Transformer encoder configuration (`vision_config`).
    pub vision: Option<VisionConfig>,
    /// Special multimodal boundary and pad token IDs.
    pub vision_tokens: VisionSpecialTokens,
}

impl ModelConfig {
    /// Reads and parses `config.json` from a local model directory (or parent of a `.fitq` file).
    pub fn from_dir(model_dir: &Path) -> Result<Self, ModelError> {
        let (dir, _) = crate::split_fitq_file_path(model_dir);
        let cfg_path = dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
            path: cfg_path.clone(),
            source,
        })?;
        let model_id = dir
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToOwned::to_owned)
            .or_else(|| {
                fs::canonicalize(dir).ok().and_then(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .map(ToOwned::to_owned)
                })
            })
            .unwrap_or_else(|| "unknown".to_owned());
        Self::from_json_str(&model_id, &raw)
    }

    /// Parses a model configuration directly from a JSON string.
    pub fn from_json_str(model_id: &str, json_str: &str) -> Result<Self, ModelError> {
        let root: Value = serde_json::from_str(json_str)?;
        let model_type = root
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let quantization = QuantizationMap::from_value(&root);
        let oqh = OqhConfig::parse_from_root(&root)?;

        let architecture = match model_type.as_str() {
            "qwen4_moe" | "qwen4_moe_text" => {
                let text_node = root.get("text_config").unwrap_or(&root);
                let text_cfg: Qwen4MoeTextConfig = serde_json::from_value(text_node.clone())?;
                ModelArchitecture::Qwen4Moe(Box::new(text_cfg))
            }
            "inkling2_loop" | "inkling2_loop_text" | "inkling2" => {
                let text_node = root.get("text_config").unwrap_or(&root);
                let text_cfg: Inkling2LoopConfig = serde_json::from_value(text_node.clone())?;
                text_cfg.validate().map_err(ModelError::InvalidShape)?;
                ModelArchitecture::Inkling2Loop(Box::new(text_cfg))
            }
            _ => ModelArchitecture::Unsupported { model_type },
        };

        let vision = root
            .get("vision_config")
            .and_then(|v| serde_json::from_value::<VisionConfig>(v.clone()).ok());
        let vision_tokens = VisionSpecialTokens::from_root(&root);

        Ok(Self {
            model_id: model_id.to_owned(),
            architecture,
            quantization,
            oqh,
            vision,
            vision_tokens,
        })
    }

    /// Returns `true` when the architecture mixes `GatedDeltaNet` and full attention.
    #[must_use]
    pub fn is_hybrid_gdn(&self) -> bool {
        matches!(
            &self.architecture,
            ModelArchitecture::Qwen4Moe(cfg) if cfg.linear_layer_count() > 0
        )
    }

    /// Returns `true` when this is an Inkling 2 checkpoint.
    #[must_use]
    pub fn is_inkling2(&self) -> bool {
        matches!(&self.architecture, ModelArchitecture::Inkling2Loop(_))
    }

    /// Estimates the effective bit-width of the checkpoint's bulk memory tables (`PLE` + `MoE`).
    ///
    /// Returns `Some(16)` for unquantized BF16/F16 checkpoints (`quantization` absent and neither
    /// `oQh` nor `.fitq`), `None` for compact trellis/FITQ packs, and `Some(bits)` for MLX affine.
    #[must_use]
    pub fn effective_bulk_bits(&self, is_fitq: bool) -> Option<u8> {
        if let Some(bits) = self.quantization.effective_bulk_bits() {
            return Some(bits);
        }
        if self.oqh.is_some() || is_fitq {
            None
        } else {
            Some(16)
        }
    }
}
