use oxil_backend::{MlxBackend, RawDType, TensorShape};

use crate::chat_template::{ChatMessage, ChatRole, ReasoningEffort};
use crate::config::{ModelArchitecture, ModelConfig};
use crate::inkling2::chat::render_inkling_turn_segments;
use crate::inkling2::keys::{InklingLayout, NormalizedKeys};
use crate::inkling2::loader::infer_quant;
use crate::tool_call::ChatToolCall;

const MINI_CONFIG: &str = r#"{
  "model_type": "inkling2_loop",
  "eos_token_id": 200006,
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "text_config": {
    "model_type": "inkling2_loop_text",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 1048576,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "swa_head_dim": 128,
    "sliding_window_size": 1024,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "d_rel": 16,
    "rel_extent": 1024,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "sconv_kernel_size": 4,
    "intermediate_size": 1152,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "n_shared_experts": 0,
    "route_scale": 8.0,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true,
    "use_value_norm_no_gamma": true,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "final_logit_softcapping": 30.0,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
  }
}"#;

#[test]
fn parses_mini_config_and_schedule() -> Result<(), crate::ModelError> {
    let cfg = ModelConfig::from_json_str("inkling-4bit", MINI_CONFIG)?;
    assert!(cfg.is_inkling2());
    assert!(!cfg.is_hybrid_gdn());
    let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    assert!(text.is_mini());
    assert_eq!(text.output_vocab_size(), 200_058);
    assert!(text.layer_is_sliding(0));
    assert!(!text.layer_is_sliding(5));
    assert!(!text.layer_is_sliding(11));
    assert!(text.layer_is_sliding(6));
    assert!(!text.layer_is_sliding(23));
    let schedule = text.layer_schedule();
    assert_eq!(schedule.len(), 48);
    assert_eq!(schedule[0], (0, 0));
    assert_eq!(schedule[5], (5, 0));
    assert_eq!(schedule[6], (6, 0));
    assert_eq!(schedule[18], (6, 1));
    assert_eq!(schedule[30], (6, 2));
    assert_eq!(schedule[42], (18, 0));
    assert_eq!(schedule[47], (23, 0));
    Ok(())
}

#[test]
fn rejects_malformed_inkling_configs() {
    let cases = [
        MINI_CONFIG.replace(r#""loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}"#, r#""loop_config": null"#),
        MINI_CONFIG.replace(r#""is_varloop": false"#, r#""is_varloop": true"#),
        MINI_CONFIG.replace(r#""core_start": 6"#, r#""core_start": 5"#),
        MINI_CONFIG.replace(r#""num_passes": 3"#, r#""num_passes": 0"#),
        MINI_CONFIG.replace(r#""local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22]"#, r#""local_layer_ids": [0, 99]"#),
        MINI_CONFIG.replace(r#""n_shared_experts": 0"#, r#""n_shared_experts": 1"#),
        MINI_CONFIG.replace(r#""num_experts_per_tok": 8"#, r#""num_experts_per_tok": 129"#),
        MINI_CONFIG.replace(r#""final_logit_softcapping": 30.0"#, r#""q_bias": true"#),
    ];
    for (i, raw) in cases.iter().enumerate() {
        let err = ModelConfig::from_json_str("bad", raw);
        assert!(err.is_err(), "malformed config case {i} should fail");
    }
}

#[test]
fn normalizes_all_three_inkling_layouts() -> Result<(), crate::ModelError> {
    let cfg = ModelConfig::from_json_str("inkling", MINI_CONFIG)?;
    let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    let mlx_lm = vec![
        "model.language_model.layers.0.self_attn.q_proj.weight".to_owned(),
        "model.language_model.layers.5.self_attn.k_sconv.weight_proj.weight".to_owned(),
        "model.language_model.layers.5.self_attn.k_sconv.static_weight".to_owned(),
        "model.language_model.layers.6.q_message_gate.down_proj.weight".to_owned(),
        "model.language_model.layers.0.mlp.experts.gate_up_proj.weight".to_owned(),
        "model.language_model.message_input.query".to_owned(),
        "model.language_model.layers.0.post_attention_convolution.conv1d.weight".to_owned(),
    ];
    let keys = NormalizedKeys::build(&mlx_lm, &text)?;
    assert_eq!(keys.layout, InklingLayout::MlxLm);
    assert!(keys.contains("model.layers.0.attn.q_proj.weight"));
    assert!(keys.contains("model.layers.5.attn.k_conv_proj.weight"));
    assert!(keys.contains("model.layers.5.attn.k_static"));
    assert!(keys.contains("model.layers.6.q_message_gate.down_proj.weight"));
    assert!(keys.contains("model.layers.0.mlp.experts.gate_up_proj.weight"));
    assert!(keys.contains("model.message_queries"));
    assert!(keys.contains("model.layers.0.attn_conv"));

    let mlx_vlm_keys = vec![
        "language_model.model.layers.0.self_attn.q_proj.weight".to_owned(),
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight".to_owned(),
        "language_model.model.layers.0.mlp.gate_weight".to_owned(),
        "language_model.model.message_queries".to_owned(),
        "language_model.lm_head.weight".to_owned(),
    ];
    let keys = NormalizedKeys::build(&mlx_vlm_keys, &text)?;
    assert_eq!(keys.layout, InklingLayout::MlxVlm);
    assert!(keys.contains("model.layers.0.attn.q_proj.weight"));
    assert!(keys.contains("model.layers.0.mlp.experts.gate_proj.weight"));
    assert!(keys.contains("model.layers.0.mlp.gate.weight"));
    assert!(keys.contains("model.message_queries"));
    assert!(keys.contains("lm_head.weight"));

    let original = vec![
        "model.llm.layers.0.attn.wq_du.weight".to_owned(),
        "model.llm.layers.0.attn.k_sconv.weight".to_owned(),
        "model.llm.layers.0.controllers.attn.down_weight".to_owned(),
        "model.llm.layers.0.mlp.experts.w13_weight".to_owned(),
        "model.llm.attn_res.attn_queries.0".to_owned(),
        "model.llm.attn_res.mlp_queries.0".to_owned(),
        "model.llm.middle_cycle_cross_pass_queries".to_owned(),
        "model.llm.unembed.weight".to_owned(),
    ];
    let keys = NormalizedKeys::build(&original, &text)?;
    assert_eq!(keys.layout, InklingLayout::Original);
    assert!(keys.contains("model.layers.0.attn.q_proj.weight"));
    assert!(keys.contains("model.layers.0.attn.k_conv"));
    assert!(keys.contains("model.layers.0.q_message_gate.down_proj.weight"));
    assert!(keys.contains("model.layers.0.mlp.experts.gate_up_proj.weight"));
    assert!(keys.contains("model.layers.1.attn_input.query"));
    assert!(keys.contains("model.layers.0.mlp_input.query"));
    assert!(keys.contains("model.message_q_raw"));
    assert!(keys.contains("lm_head.weight"));
    Ok(())
}

#[test]
fn rejects_unknown_layout() -> Result<(), crate::ModelError> {
    let cfg = ModelConfig::from_json_str("inkling", MINI_CONFIG)?;
    let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    let keys = vec!["something.else.weight".to_owned()];
    assert!(NormalizedKeys::build(&keys, &text).is_err());
    Ok(())
}

#[test]
fn infers_affine_and_native_expert_quant_specs() -> Result<(), crate::ModelError> {
    let backend = match MlxBackend::new() {
        Ok(b) => b,
        Err(oxil_backend::BackendError::GpuUnavailable) => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    // Affine 4-bit gs=64: in=2304 -> packed=288, scales=36 BF16.
    let w_bytes = vec![0_u8; 4 * 288 * 4];
    let weight =
        backend.tensor_from_raw_bytes(&w_bytes, &TensorShape::new(vec![4, 288]), RawDType::U32)?;
    let s_bytes = vec![0_u8; 4 * 36 * 2];
    let scales =
        backend.tensor_from_raw_bytes(&s_bytes, &TensorShape::new(vec![4, 36]), RawDType::Bf16)?;
    let (bits, group, mode) = infer_quant(&weight, &scales, 2304, false)?;
    assert_eq!((bits, group, mode.as_str()), (4, 64, "affine"));

    // NVFP4 expert: in=2304 -> packed=288, scales=144 U8.
    let s_bytes = vec![0_u8; 4 * 144];
    let scales =
        backend.tensor_from_raw_bytes(&s_bytes, &TensorShape::new(vec![4, 144]), RawDType::U8)?;
    let (bits, group, mode) = infer_quant(&weight, &scales, 2304, true)?;
    assert_eq!((bits, group, mode.as_str()), (4, 16, "nvfp4"));
    Ok(())
}

fn render(
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    effort: ReasoningEffort,
) -> Result<String, crate::ModelError> {
    Ok(render_inkling_turn_segments(messages, tools, effort)?
        .into_iter()
        .map(|s| s.text)
        .collect())
}

#[test]
fn renders_inkling_chat_template_like_omlx() -> Result<(), crate::ModelError> {
    let user = vec![ChatMessage::text(ChatRole::User, "Hello")];
    assert_eq!(
        render(&user, &[], ReasoningEffort::High)?,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
    );
    assert_eq!(
        render(&user, &[], ReasoningEffort::Low)?,
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
    );
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Ping",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}
        }
    })];
    assert_eq!(
        render(&user, &tools, ReasoningEffort::High)?,
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Ping\",\"name\":\"ping\",\"parameters\":{\"properties\":{\"x\":{\"type\":\"integer\"}},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
    );
    let history = vec![
        ChatMessage::text(ChatRole::User, "Hi"),
        ChatMessage {
            role: ChatRole::Assistant,
            content: "Hello!".to_owned(),
            parts: Vec::new(),
            reasoning_content: Some("think".to_owned()),
            tool_calls: vec![ChatToolCall {
                id: "c1".to_owned(),
                name: "ping".to_owned(),
                arguments: r#"{"x":1}"#.to_owned(),
            }],
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: "pong".to_owned(),
            parts: Vec::new(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("c1".to_owned()),
        },
    ];
    assert_eq!(
        render(&history, &[], ReasoningEffort::High)?,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|>Hello!<|end_message|><|message_model|>ping<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{\"x\":1}}<|end_message|><|content_model_end_sampling|><|message_tool|>ping<|content_text|>pong<|end_message|>"
    );

    Ok(())
}
