//! Real sockets and the production scheduler. Only the score function is synthetic.
use super::tests::replica;
use super::*;
use serde_json::{Value, json};
use std::net::SocketAddr;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::timeout,
};
async fn request(addr: SocketAddr, path: &str, key: &str, data: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let method = if data.is_empty() { "GET" } else { "POST" };
    let headers = format!(
        "{method} {path} HTTP/1.0\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        data.len()
    );
    s.write_all(headers.as_bytes()).await.unwrap();
    s.write_all(data.as_bytes()).await.unwrap();
    let mut out = String::new();
    timeout(Duration::from_secs(8), s.read_to_string(&mut out))
        .await
        .unwrap()
        .unwrap_or_else(|e| panic!("{method} {path}: {e}, received {out:?}"));
    let (header, body) = out.split_once("\r\n\r\n").unwrap();
    (
        header.split_whitespace().nth(1).unwrap().parse().unwrap(),
        body.into(),
    )
}

#[tokio::test]
async fn loopback_serving() {
    let (mut scheduler, client) = replica(
        EngineConfig {
            max_waiting: 1,
            ..Default::default()
        },
        32,
    );
    let addr = "127.0.0.1:0";
    let listener = TcpListener::bind(addr).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (close, done) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(crate::server::serve(
        listener,
        client.clone(),
        "demo".into(),
        Some("test".into()),
        async move {
            let _ = done.await;
        },
    ));
    let raw = "/v1/completions";
    let chat = "/v1/chat/completions";
    let plain = json!({"model":"demo","prompt":"a","max_tokens":3});
    let data = plain.to_string();
    assert_eq!(request(addr, "/health", "bad", "").await.0, 401);
    for path in ["/ready", "/health", "/v1/models"] {
        assert_eq!(request(addr, path, "test", "").await.0, 200);
    }
    for (body, status) in [
        ("{}".to_string(), 400),
        ("{".into(), 400),
        (json!({"model":"other","prompt":"a"}).to_string(), 404),
        (
            json!({"model":"demo","prompt":"a","max_tokens":4096}).to_string(),
            400,
        ),
        (
            json!({"model":"demo","prompt":"a","top_p":0}).to_string(),
            400,
        ),
    ] {
        assert_eq!(request(addr, raw, "test", &body).await.0, status);
    }
    let full = client.submit_ids(vec![0], 1).unwrap();
    assert_eq!(request(addr, raw, "test", &data).await.0, 429);
    drop(full);
    // Dropping the handle signals cancellation. The owner must retire it
    // before the next HTTP call can occupy the single waiting slot.
    assert!(!scheduler.step(|_, _| unreachable!()).unwrap());
    assert_eq!(client.metrics().cancelled, 1);
    let worker = std::thread::spawn(move || {
        loop {
            let busy = scheduler
                .step(|b, out| {
                    out.fill(if b.ids == [2] { 9 } else { 1 });
                    for d in b.sampling.details.iter_mut().flatten() {
                        d.id = 1;
                        d.top.push(crate::sampling::Alternative {
                            id: 0,
                            logprob: -1.,
                        });
                    }
                    Ok(())
                })
                .unwrap();
            if !busy && scheduler.shared.lock().closed {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    for (is_chat, path) in [(false, raw), (true, chat)] {
        for stream in [false, true] {
            let mut body = if is_chat {
                json!({"model":"demo","messages":[{"role":"user","content":"abc"}],"max_tokens":3,"logprobs":true,"top_logprobs":1})
            } else {
                let mut p = plain.clone();
                p["logprobs"] = json!(1);
                p
            };
            if stream {
                body["stream"] = json!(true);
                body["stream_options"] = json!({"include_usage":true});
            }
            let (status, result) = request(addr, path, "test", &body.to_string()).await;
            assert_eq!(status, 200, "{result}");
            if stream {
                let mut events = result
                    .lines()
                    .filter_map(|l| l.strip_prefix("data: "))
                    .collect::<Vec<_>>();
                assert_eq!(events.pop(), Some("[DONE]"));
                let parts = events
                    .into_iter()
                    .map(|s| serde_json::from_str::<Value>(s).unwrap())
                    .collect::<Vec<_>>();
                assert!(parts.iter().all(|p| p["id"] == parts[0]["id"]));
                assert_eq!(parts.last().unwrap()["usage"]["completion_tokens"], 3);
                assert_eq!(
                    parts[parts.len() - 2]["choices"][0]["finish_reason"],
                    "length"
                );
                let text = parts
                    .iter()
                    .filter_map(|p| {
                        if is_chat {
                            p["choices"][0]["delta"]["content"].as_str()
                        } else {
                            p["choices"][0]["text"].as_str()
                        }
                    })
                    .collect::<String>();
                assert_eq!(text, "bbb");
            } else {
                let obj: Value = serde_json::from_str(&result).unwrap();
                let choice = &obj["choices"][0];
                assert_eq!(
                    if is_chat {
                        &choice["message"]["content"]
                    } else {
                        &choice["text"]
                    },
                    "bbb"
                );
                assert!(!choice["logprobs"].is_null());
            }
        }
    }
    let (status, b) = request(
        addr,
        raw,
        "test",
        &json!({"model":"demo","prompt":"c","stream":true}).to_string(),
    )
    .await;
    assert_eq!(status, 200);
    assert!(b.contains("inference failed") && !b.contains("[DONE]"));
    let body = json!({"model":"demo","prompt":"a","stop":["bb"],"logprobs":1});
    let (_, stopped) = request(addr, raw, "test", &body.to_string()).await;
    assert_eq!(
        serde_json::from_str::<Value>(&stopped).unwrap()["choices"][0]["text"],
        ""
    );
    client.shutdown();
    worker.join().unwrap();
    assert!(
        request(addr, "/metrics", "test", "")
            .await
            .1
            .contains("vulk_output_tokens_total 14\n")
    );
    assert_eq!(request(addr, "/ready", "test", "").await.0, 503);
    assert_eq!(request(addr, raw, "test", &data).await.0, 503);
    close.send(()).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn multi_replica_http_keeps_serving_after_one_owner_fails() {
    let (mut a, x) = replica(EngineConfig::default(), 8);
    let (mut b, y) = replica(EngineConfig::default(), 8);
    let router = Router::group(vec![x, y], Routing::RoundRobin).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (close, done) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(crate::server::serve(
        listener,
        router.clone(),
        "demo".into(),
        None,
        async move {
            let _ = done.await;
        },
    ));
    let send = || {
        tokio::spawn(request(
            addr,
            "/v1/completions",
            "",
            r#"{"model":"demo","prompt":"a","max_tokens":1}"#,
        ))
    };
    let wait = |i: usize| {
        let client = router.clone();
        async move {
            timeout(Duration::from_secs(5), async {
                while client.replica_metrics()[i].waiting == 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap()
        }
    };
    let failed = send();
    wait(0).await;
    let live = send();
    wait(1).await;
    assert!(a.step(|_, _| Err(GenerationError::Unhealthy)).is_err());
    assert_eq!(failed.await.unwrap().0, 503);
    assert_eq!(request(addr, "/ready", "", "").await.0, 200);
    let next = send();
    timeout(Duration::from_secs(5), async {
        while router.replica_metrics()[1].waiting < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        b.step(|_, out| {
            out.fill(1);
            Ok(())
        })
        .unwrap()
    );
    let mut ids = std::collections::HashSet::new();
    for reply in [live, next] {
        let (status, body) = reply.await.unwrap();
        assert_eq!(status, 200);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["choices"][0]["text"], "b");
        assert!(ids.insert(body["id"].as_str().unwrap().to_owned()));
    }
    let metrics = request(addr, "/metrics", "", "").await.1;
    for expected in [
        "vulk_replicas_ready 1",
        r#"vulk_replica_assigned_total{replica="0"} 1"#,
        r#"vulk_replica_assigned_total{replica="1"} 2"#,
        "vulk_completed_total 2",
        "vulk_failed_total 1",
    ] {
        assert!(
            metrics.contains(expected),
            "missing {expected} in {metrics}"
        )
    }
    drop(b);
    assert_eq!(request(addr, "/ready", "", "").await.0, 503);
    close.send(()).unwrap();
    server.await.unwrap().unwrap();
}
