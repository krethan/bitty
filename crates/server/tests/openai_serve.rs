//! OpenAI-compatible HTTP integration tests and continuous-batching parity.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use bitllm_runtime::{Model, ModelConfig, PrefixCacheConfig, Sampler};
use bitllm_server::chat_template::ChatTemplateKind;
use bitllm_server::metrics::Metrics;
use bitllm_server::server::{create_router, AppState};
use bitllm_server::worker::{InferenceWorker, DEFAULT_QUEUE_CAPACITY};
use bitllm_tokenizer::BpeTokenizer;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;
use tower::ServiceExt;

fn test_tokenizer() -> Arc<BpeTokenizer> {
    let mut vocab = HashMap::new();
    vocab.insert("hello".to_string(), 0);
    vocab.insert("world".to_string(), 1);
    vocab.insert("eos".to_string(), 2);
    vocab.insert("h".to_string(), 3);
    vocab.insert("e".to_string(), 4);
    vocab.insert("l".to_string(), 5);
    vocab.insert("o".to_string(), 6);
    vocab.insert("w".to_string(), 7);
    vocab.insert("r".to_string(), 8);
    vocab.insert("d".to_string(), 9);
    vocab.insert(" ".to_string(), 10);
    Arc::new(BpeTokenizer::from_vocab_and_merges(vocab, vec![]))
}

fn test_model() -> Model {
    Model::new(ModelConfig::tiny_test())
}

async fn test_state() -> Arc<AppState> {
    test_state_with_batch(DEFAULT_QUEUE_CAPACITY, 8).await
}

async fn test_state_with_batch(queue: usize, max_batch: usize) -> Arc<AppState> {
    let metrics = Arc::new(Metrics::new());
    let tokenizer = test_tokenizer();
    let worker = InferenceWorker::with_options(
        test_model(),
        Arc::clone(&metrics),
        queue,
        max_batch,
        Some(PrefixCacheConfig::default()),
        None,
        Arc::clone(&tokenizer),
    );
    Arc::new(AppState {
        worker,
        tokenizer,
        metrics,
        model_name: Arc::new(tokio::sync::RwLock::new("test-model".to_string())),
        model_source: Arc::new(tokio::sync::RwLock::new("builtin:tiny".to_string())),
        chat_template: ChatTemplateKind::Plain,
        eos_token: Some(2),
    })
}

async fn post_json(app: axum::Router, uri: &str, body: serde_json::Value) -> (StatusCode, String) {
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn list_models_openai_shape() {
    let state = test_state().await;
    let app = create_router(state);
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "list");
    assert_eq!(json["data"][0]["id"], "test-model");
    assert_eq!(json["data"][0]["object"], "model");
}

#[tokio::test]
async fn chat_completions_non_streaming_schema() {
    let state = test_state().await;
    let app = create_router(state);
    let (status, body) = post_json(
        app,
        "/v1/chat/completions",
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["object"], "chat.completion");
    assert!(json["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(json["choices"][0]["message"]["role"], "assistant");
    assert!(json["choices"][0]["finish_reason"].is_string());
    assert!(json["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(json["usage"]["completion_tokens"], 4);
    assert_eq!(
        json["usage"]["total_tokens"].as_u64().unwrap(),
        json["usage"]["prompt_tokens"].as_u64().unwrap() + 4
    );
}

#[tokio::test]
async fn completions_non_streaming_schema() {
    let state = test_state().await;
    let app = create_router(state);
    let (status, body) = post_json(
        app,
        "/v1/completions",
        json!({
            "model": "test-model",
            "prompt": "hello",
            "max_tokens": 3,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["object"], "text_completion");
    assert!(json["choices"][0]["text"].is_string());
    assert!(json["usage"]["completion_tokens"].as_u64().unwrap() <= 3);
}

#[tokio::test]
async fn chat_completions_sse_done_and_role() {
    let state = test_state().await;
    let app = create_router(state);
    let (status, body) = post_json(
        app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("data:"), "{body}");
    assert!(body.contains("chat.completion.chunk"), "{body}");
    assert!(body.contains("\"role\":\"assistant\"") || body.contains("\"role\": \"assistant\""));
    assert!(body.contains("data: [DONE]"), "{body}");
    assert!(body.contains("finish_reason"), "{body}");
    assert!(body.contains("\"usage\""), "{body}");
}

#[tokio::test]
async fn completions_sse_done() {
    let state = test_state().await;
    let app = create_router(state);
    let (status, body) = post_json(
        app,
        "/v1/completions",
        json!({
            "prompt": "hello",
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("text_completion"), "{body}");
    assert!(body.contains("data: [DONE]"), "{body}");
}

#[tokio::test]
async fn stop_sequence_trims_completion() {
    let state = test_state().await;
    let app = create_router(state);
    // Zero-init tiny model + greedy always samples token 0, which this
    // tokenizer decodes as "hello". Two tokens produce "hellohello".
    let (status, body) = post_json(
        app,
        "/v1/completions",
        json!({
            "prompt": "hello",
            "max_tokens": 8,
            "temperature": 0.0,
            "stop": "hellohello"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    let text = json["choices"][0]["text"].as_str().unwrap();
    assert!(
        !text.contains("hellohello"),
        "stop sequence was not trimmed: {text}"
    );
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn max_completion_tokens_alias() {
    let state = test_state().await;
    let app = create_router(state);
    let (status, body) = post_json(
        app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 2,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn concurrent_continuous_batching_matches_sequential() {
    let state = test_state_with_batch(64, 4).await;
    let app = create_router(state);

    let sequential = {
        let mut texts = Vec::new();
        for (prompt, max_tokens) in [("hello", 2usize), ("hello world", 5), ("world", 3)] {
            let (status, body) = post_json(
                app.clone(),
                "/v1/completions",
                json!({
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": 0.0
                }),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let json: serde_json::Value = serde_json::from_str(&body).unwrap();
            texts.push(json["choices"][0]["text"].as_str().unwrap().to_string());
        }
        texts
    };

    let (a, b, c) = tokio::join!(
        post_json(
            app.clone(),
            "/v1/completions",
            json!({"prompt": "hello", "max_tokens": 2, "temperature": 0.0}),
        ),
        post_json(
            app.clone(),
            "/v1/completions",
            json!({"prompt": "hello world", "max_tokens": 5, "temperature": 0.0}),
        ),
        post_json(
            app.clone(),
            "/v1/completions",
            json!({"prompt": "world", "max_tokens": 3, "temperature": 0.0}),
        ),
    );
    for (got, expected) in [a, b, c].into_iter().zip(sequential.iter()) {
        assert_eq!(got.0, StatusCode::OK, "{}", got.1);
        let json: serde_json::Value = serde_json::from_str(&got.1).unwrap();
        assert_eq!(json["choices"][0]["text"].as_str().unwrap(), expected);
    }
}

#[tokio::test]
async fn prefix_cache_hits_on_shared_chat_system_prompt() {
    let state = test_state().await;
    let app = create_router(state.clone());
    let body = json!({
        "messages": [
            {"role": "system", "content": "hello"},
            {"role": "user", "content": "world"}
        ],
        "max_tokens": 2,
        "temperature": 0.0
    });
    let (s1, _) = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
    assert_eq!(s1, StatusCode::OK);
    let (s2, _) = post_json(app, "/v1/chat/completions", body).await;
    assert_eq!(s2, StatusCode::OK);

    // Allow the worker to publish prefix stats.
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let health = state.metrics.prefix_cache_health();
    assert!(
        health["hits"].as_u64().unwrap_or(0) >= 1,
        "expected prefix-cache hit, health={health}"
    );
}

#[tokio::test]
async fn client_disconnect_releases_slot() {
    let state = test_state_with_batch(8, 1).await;
    let app = create_router(state.clone());

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_string(&json!({
                        "prompt": "hello",
                        "max_tokens": 64,
                        "temperature": 0.0,
                        "stream": true
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    // Drop the SSE body without reading it to completion.
    drop(response);

    // A follow-up request must still complete (slot reused after cancel).
    let (status, body) = post_json(
        app,
        "/v1/completions",
        json!({"prompt": "hello", "max_tokens": 2, "temperature": 0.0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn runtime_continuous_batch_matches_sequential_generate() {
    let config = ModelConfig::tiny_test();
    let sampler = Sampler::greedy();
    let prompts: Vec<Vec<u32>> = vec![vec![1, 2], vec![3, 4, 5, 6], vec![7]];
    let max_tokens = [3usize, 6, 2];

    let mut sequential = Model::new(config.clone());
    let mut expected = Vec::new();
    for (p, n) in prompts.iter().zip(max_tokens) {
        expected.push(sequential.generate(p, n, &sampler));
        sequential.clear_cache();
    }

    let mut model = Model::new(config);
    let mut batch = bitllm_runtime::ContinuousBatch::new(2);
    // Stagger admission: first two, then the third after the short one finishes.
    batch.submit(&prompts[0], max_tokens[0], None);
    batch.submit(&prompts[1], max_tokens[1], None);
    let mut got = vec![Vec::new(); 3];
    let mut submitted_third = false;
    let mut iters = 0;
    while (batch.is_running() || !submitted_third) && iters < 1000 {
        if !submitted_third && batch.active_count() < 2 {
            batch.submit(&prompts[2], max_tokens[2], None);
            submitted_third = true;
        }
        model.continuous_step(&mut batch, &sampler, None);
        for seq in batch.pop_completed() {
            got[seq.id as usize] = seq.tokens;
        }
        iters += 1;
    }
    assert_eq!(got, expected);
}
