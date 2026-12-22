use inferrax::{Server, ServerConfig};
use serde_json::{Value, json};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax-server-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let f = Self(dir);
        fs::write(
            f.0.join("config.json"),
            json!({
                "model_type": "qwen3_next",
                "num_hidden_layers": 1,
                "hidden_size": 2,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 1,
                "linear_key_head_dim": 1,
                "linear_value_head_dim": 1,
                "linear_conv_kernel_dim": 2,
                "vocab_size": 5,
                "max_position_embeddings": 64,
                "layer_types": ["linear_attention"],
                "tie_word_embeddings": false,
                "rms_norm_eps": 1e-6
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            f.0.join("generation_config.json"),
            json!({"eos_token_id": [4]}).to_string(),
        )
        .unwrap();
        // Minimal valid HuggingFace tokenizers WordLevel JSON with ChatML control tokens.
        fs::write(
            f.0.join("tokenizer.json"),
            json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [
                    {"id": 3, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 4, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "hello": 0,
                        "world": 1,
                        "<unk>": 2,
                        "<|im_start|>": 3,
                        "<|im_end|>": 4
                    },
                    "unk_token": "<unk>"
                }
            })
            .to_string(),
        )
        .unwrap();

        let mut header = json!({});
        let mut data = Vec::new();
        let mut add = |name: &str, shape: &[usize], values: &[f32]| {
            let start = data.len();
            assert_eq!(shape.iter().product::<usize>(), values.len());
            data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            header[name] = json!({"dtype":"F32", "shape":shape, "data_offsets":[start, data.len()]});
        };
        add("model.embed_tokens.weight", &[5, 2], &[
            1.0, 0.0,
            0.0, 1.0,
            0.5, 0.5,
            0.2, 0.8,
            0.0, 0.0,
        ]);
        // Strongly prefer token 0 ("hello") and 1 ("world") so generation produces real text.
        add("lm_head.weight", &[5, 2], &[
            2.0, 1.0,
            1.0, 2.0,
            -2.0, -2.0,
            -2.0, -2.0,
            -2.0, -2.0,
        ]);
        add("model.norm.weight", &[2], &[1.0, 1.0]);
        let mut layer = |name: &str, shape: &[usize], values: &[f32]| {
            add(&format!("model.layers.0.{name}"), shape, values);
        };
        layer("input_layernorm.weight", &[2], &[1.0, 1.0]);
        layer("post_attention_layernorm.weight", &[2], &[1.0, 1.0]);
        layer("linear_attn.in_proj_qkvz.weight", &[4, 2], &[1., 0., 1., 0., 1., 0., 0., 1.]);
        layer("linear_attn.in_proj_ba.weight", &[2, 2], &[0.; 4]);
        layer("linear_attn.conv1d.weight", &[3, 2, 1], &[1.; 6]);
        layer("linear_attn.A_log", &[1], &[0.]);
        layer("linear_attn.dt_bias", &[1], &[0.]);
        layer("linear_attn.norm.weight", &[1], &[1.]);
        layer("linear_attn.out_proj.weight", &[2, 1], &[2., 0.]);
        for proj in ["gate", "up", "down"] {
            layer(&format!("mlp.{proj}_proj.weight"), &[2, 2], &[0.; 4]);
        }

        let mut hdr = header.to_string();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(' ');
        }
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(hdr.as_bytes());
        bytes.extend(data);
        fs::write(f.0.join("model.safetensors"), bytes).unwrap();
        f
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn http_call(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head.to_owned(), resp_body.to_owned())
}

#[test]
fn serves_openai_and_anthropic_sync_and_streaming_endpoints() {
    let f = Fixture::new();
    let mut cfg = ServerConfig::new(f.0.clone());
    cfg.port = 0;
    cfg.model_name = "test-model".to_owned();
    cfg.shared_cache_bytes = 0;
    cfg.expert_cache_bytes = 0;
    cfg.max_sequences = 3;
    cfg.max_model_len = Some(48);
    cfg.token_budget = 32;

    // SAFETY: fixture directory stays immutable until after server thread joins.
    let server = unsafe { Server::start(cfg) }.unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || {
        server.run().unwrap();
    });

    // 1. Health & /v1/models & CORS OPTIONS
    let (st, _, body) = http_call(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["engine"], "inferrax");
    assert_eq!(v["max_model_len"], 48);
    assert_eq!(v["concurrency"], 3);

    let (st, _, body) = http_call(addr, "GET", "/v1/models", None);
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "test-model");
    assert_eq!(v["data"][0]["max_model_len"], 48);

    let (st, hdr, _) = http_call(addr, "OPTIONS", "/v1/messages", None);
    assert_eq!(st, 204);
    assert!(hdr.contains("Access-Control-Allow-Origin: *"));

    // 2. OpenAI /v1/chat/completions (non-streaming, Turn 1 -> Turn 2 prefix cache hit!)
    let req = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3,
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let turn1_reply = v["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
    assert!(!turn1_reply.is_empty());

    // Turn 2 extends Turn 1's conversation and must hit the warm GPU prefix cache.
    let req2 = json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": turn1_reply},
            {"role": "user", "content": "world"}
        ],
        "max_tokens": 2,
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req2));
    assert_eq!(st, 200, "body={body}");
    let v2: Value = serde_json::from_str(&body).unwrap();
    assert!(
        v2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0,
        "expected OpenAI Turn 2 prefix cache hit, got: {v2}"
    );

    // 3. OpenAI /v1/chat/completions (SSE streaming + include_usage)
    let req = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (st, hdr, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req));
    assert_eq!(st, 200);
    assert!(hdr.contains("text/event-stream"));
    assert!(body.contains("chat.completion.chunk"));
    assert!(body.contains("\"completion_tokens\":3"));
    assert!(body.contains("prompt_tokens_details"));
    assert!(body.contains("data: [DONE]"));

    // 4. OpenAI /v1/completions (non-streaming)
    let req = json!({
        "model": "test-model",
        "prompt": "hello",
        "max_tokens": 2
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/completions", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["usage"]["completion_tokens"], 2);

    // 5. Anthropic /v1/messages/count_tokens
    let req = json!({
        "model": "test-model",
        "system": "hello",
        "messages": [{"role": "user", "content": "world"}]
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/messages/count_tokens", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["input_tokens"].as_u64().unwrap() > 0);

    // 6. Anthropic /v1/messages (non-streaming, with ?beta=true, cache_control, Turn 1 -> Turn 2 cache hit!)
    let req = json!({
        "model": "test-model",
        "max_tokens": 3,
        "system": [{"type": "text", "text": "world", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/messages?beta=true", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert_eq!(v["content"][0]["type"], "text");
    assert_eq!(v["usage"]["output_tokens"], 3);
    assert!(v["usage"]["cache_creation_input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(v["usage"]["cache_read_input_tokens"], 0);
    assert_eq!(v["stop_reason"], "max_tokens");
    let anth_turn1 = v["content"][0]["text"].as_str().unwrap().to_owned();

    // Anthropic Turn 2 (SSE streaming) must hit the cached prefix and report cache_read_input_tokens > 0 in message_start.
    let req2 = json!({
        "model": "test-model",
        "max_tokens": 2,
        "stream": true,
        "system": [{"type": "text", "text": "world", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": anth_turn1},
            {"role": "user", "content": "world"}
        ]
    })
    .to_string();
    let (st, hdr, body) = http_call(addr, "POST", "/v1/messages", Some(&req2));
    assert_eq!(st, 200, "body={body}");
    assert!(hdr.contains("text/event-stream"));
    for ev in [
        "event: message_start",
        "event: ping",
        "event: content_block_start",
        "event: content_block_delta",
        "event: content_block_stop",
        "event: message_delta",
        "event: message_stop",
    ] {
        assert!(body.contains(ev), "missing SSE event '{ev}' in:\n{body}");
    }
    assert!(
        !body.contains("\"cache_read_input_tokens\":0"),
        "expected Anthropic Turn 2 SSE cache_read_input_tokens > 0 in:\n{body}"
    );

    // 7. Health endpoint reflects live prefix cache hits
    let (st, _, body) = http_call(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    let h: Value = serde_json::from_str(&body).unwrap();
    assert!(h["prefix_cache"]["hits"].as_u64().unwrap() >= 2, "health={h}");
    assert!(h["prefix_cache"]["cached_tokens_read"].as_u64().unwrap() > 0, "health={h}");

    // 8. Error handling (400 invalid JSON + 404 unknown route)
    let (st, _, body) = http_call(addr, "POST", "/v1/messages", Some("{bad"));
    assert_eq!(st, 400);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "error");

    let (st, _, _) = http_call(addr, "GET", "/v1/nonexistent", None);
    assert_eq!(st, 404);

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}
