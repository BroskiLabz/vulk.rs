//! Text-only Chat Completions and Completions on continuously batched replicas.
use crate::{
    engine::{Client, Response as Stream},
    generation::{Finish, Generation, GenerationError},
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, FromRequest, Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, sync::Semaphore, time::timeout};
mod api;
mod metrics;
mod transport;
use metrics::Counters;

#[derive(Debug, Clone, Copy)]
struct ApiError(StatusCode, &'static str);
const BAD: ApiError = ApiError(
    StatusCode::BAD_REQUEST,
    "invalid or unsupported generation request",
);
const INTERNAL: ApiError = ApiError(StatusCode::INTERNAL_SERVER_ERROR, "inference failed");
const CLOSED: ApiError = ApiError(StatusCode::SERVICE_UNAVAILABLE, "model unavailable");
const FULL: ApiError = ApiError(StatusCode::TOO_MANY_REQUESTS, "inference queue full");
impl ApiError {
    fn body(self) -> Value {
        let kind = match self.0 {
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            StatusCode::UNAUTHORIZED => "authentication_error",
            s if s.is_client_error() => "invalid_request_error",
            _ => "server_error",
        };
        json!({"error":{"type":kind,"message":self.1,"code":self.0.as_u16(),"param":null}})
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(self.body())).into_response()
    }
}
impl From<GenerationError> for ApiError {
    fn from(e: GenerationError) -> Self {
        match e {
            GenerationError::Closed | GenerationError::Unhealthy => CLOSED,
            GenerationError::Overloaded => FULL,
            GenerationError::Budget { .. } => ApiError(
                StatusCode::BAD_REQUEST,
                "prompt and generation budget must fit the context",
            ),
            GenerationError::Sampling(e) => ApiError(StatusCode::BAD_REQUEST, e.0),
            GenerationError::Model(_) => BAD,
            GenerationError::Backpressure => {
                ApiError(StatusCode::SERVICE_UNAVAILABLE, "output stream stalled")
            }
            _ => INTERNAL,
        }
    }
}

struct App {
    client: Client,
    model: String,
    key: Option<String>,
    admission: Semaphore,
    cpu: Arc<Semaphore>,
    counters: Counters,
    instance: u128,
}
type Shared = Arc<App>;
impl App {
    fn new(client: Client, model: String, key: Option<String>) -> Shared {
        Arc::new(Self {
            client,
            model,
            key,
            admission: Semaphore::new(64),
            cpu: Arc::new(Semaphore::new(8)),
            counters: Counters::default(),
            instance: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        })
    }
}

async fn auth(State(a): State<Shared>, req: Request, next: Next) -> Result<Response, ApiError> {
    if let Some(key) = &a.key {
        let token = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.as_bytes().strip_prefix(b"Bearer "))
            .unwrap_or_default();
        if token.is_empty() || !bool::from(token.ct_eq(key.as_bytes())) {
            return Err(ApiError(StatusCode::UNAUTHORIZED, "invalid bearer token"));
        }
    }
    Ok(next.run(req).await)
}

async fn ready(State(app): State<Shared>) -> Result<&'static str, ApiError> {
    if app.client.is_closed() {
        Err(CLOSED)
    } else {
        Ok("ready\n")
    }
}

async fn models(State(app): State<Shared>) -> Json<Value> {
    Json(json!({
        "object":"list",
        "data":[{"id":app.model,"object":"model","owned_by":"vulk","created":app.instance/1_000_000_000}]
    }))
}

fn routes(a: Shared) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok\n" }))
        .route("/ready", get(ready))
        .route("/metrics", get(metrics::report))
        .route("/v1/models", get(models))
        .route(
            "/v1/chat/completions",
            post(|State(a): State<Shared>, req| generate(a, req, true)),
        )
        .route(
            "/v1/completions",
            post(|State(a): State<Shared>, req| generate(a, req, false)),
        )
        .layer(DefaultBodyLimit::max(1 << 20))
        .layer(middleware::from_fn_with_state(a.clone(), auth))
        .with_state(a)
}

async fn generate(a: Shared, req: Request, chat: bool) -> Result<Response, ApiError> {
    a.counters.requests.fetch_add(1, Relaxed);
    let arrival = Instant::now();
    let result = admit(&a, req, chat, arrival).await;
    if result.is_err() {
        a.counters.rejected.fetch_add(1, Relaxed);
    }
    let (mut reply, stream) = result?;
    if stream {
        a.counters.streaming.fetch_add(1, Relaxed);
        let events = futures_util::stream::unfold(reply, |mut reply| async move {
            let event = reply.event().await?;
            Some((Ok::<_, Infallible>(event), reply))
        });
        return Ok(Sse::new(events)
            .keep_alive(KeepAlive::default())
            .into_response());
    }
    let mut text = String::new();
    while let Some(part) = reply.next().await {
        text.push_str(&part);
    }
    let (reason, usage, scores) = reply.finish().await?;
    let choice = if chat {
        json!({"index":0,"message":{"role":"assistant","content":text},"finish_reason":reason,"logprobs":scores})
    } else {
        json!({"index":0,"text":text,"finish_reason":reason,"logprobs":scores})
    };
    Ok(Json(reply.packet(Some(choice), Some(usage))).into_response())
}

async fn admit(
    a: &Shared,
    req: Request,
    chat: bool,
    arrival: Instant,
) -> Result<(Reply, bool), ApiError> {
    let Json(input) = timeout(
        Duration::from_secs(15),
        Json::<api::Input>::from_request(req, &()),
    )
    .await
    .map_err(|_| ApiError(StatusCode::REQUEST_TIMEOUT, "request body timeout"))?
    .map_err(|e| {
        if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError(e.status(), "body exceeds 1 MiB")
        } else {
            BAD
        }
    })?;
    // Read the bounded body before rejecting a closed worker. Closing a socket
    // with unread data can reset the connection and discard the 503 response.
    if a.client.is_closed() {
        return Err(CLOSED);
    }
    let (prompt, cfg, stream, include_usage) = input.prepare(chat, &a.model, a.client.family())?;
    let score_text = (cfg.logprobs && !cfg.stop.is_empty()).then(String::new);
    let offset = if chat { 0 } else { prompt.chars().count() };
    let _slot = a.admission.try_acquire().map_err(|_| FULL)?;
    let permit = a.cpu.clone().acquire_owned().await.map_err(|_| CLOSED)?;
    let client = a.client.clone();
    let start = Instant::now();
    let response = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        client.submit_text(&prompt, cfg)
    })
    .await
    .map_err(|_| INTERNAL)??;
    a.counters
        .encode_us
        .fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    let id = format!(
        "{}-{:x}-{}",
        if chat { "chatcmpl" } else { "cmpl" },
        a.instance,
        response.id
    );
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    Ok((
        Reply {
            a: a.clone(),
            response,
            id,
            created,
            offset,
            chat,
            stream,
            include_usage,
            arrival,
            visible: false,
            score_text,
            finished: false,
            phase: if chat { Phase::Role } else { Phase::Content },
        },
        stream,
    ))
}

enum Phase {
    Role,
    Content,
    Usage(Value),
    Done,
    End,
}
struct Reply {
    a: Shared,
    response: Stream,
    id: String,
    created: u64,
    offset: usize,
    chat: bool,
    stream: bool,
    include_usage: bool,
    arrival: Instant,
    visible: bool,
    score_text: Option<String>,
    finished: bool,
    phase: Phase,
}

impl Drop for Reply {
    fn drop(&mut self) {
        let c = &self.a.counters;
        if self.stream {
            c.streaming.fetch_sub(1, Relaxed);
        }
        if !self.finished {
            c.disconnected.fetch_add(1, Relaxed);
        }
        c.elapsed_us
            .fetch_add(self.arrival.elapsed().as_micros() as u64, Relaxed);
        // Dropping Response also cancels the request if it is still running.
    }
}

impl Reply {
    async fn next(&mut self) -> Option<String> {
        let text = self.response.text.next().await?;
        if let Some(buf) = &mut self.score_text {
            buf.push_str(&text);
        }
        if !self.visible {
            self.visible = true;
            self.a
                .counters
                .first_us
                .fetch_add(self.arrival.elapsed().as_micros() as u64, Relaxed);
            self.a.counters.visible.fetch_add(1, Relaxed);
        }
        Some(text)
    }
    async fn finish(&mut self) -> Result<(&'static str, Value, Value), ApiError> {
        self.finished = true;
        // The owner sends the terminal result before closing its text channel.
        let g = self.response.result.try_recv().map_err(|_| INTERNAL)??;
        let reason = match g.finish {
            Finish::Length => "length",
            Finish::Stop | Finish::Eos => "stop",
            Finish::Cancelled => return Err(CLOSED),
        };
        let usage = api::usage(&g);
        let scores = if g.logprobs.is_empty() {
            Value::Null
        } else {
            let visible = self.score_text.take();
            let (client, chat, offset) = (self.a.client.clone(), self.chat, self.offset);
            let permit = self
                .a
                .cpu
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| CLOSED)?;
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                api::scores(&client, &g, chat, offset, visible.as_deref())
            })
            .await
            .map_err(|_| INTERNAL)??
        };
        Ok((reason, usage, scores))
    }
    fn packet(&self, choice: Option<Value>, usage: Option<Value>) -> Value {
        let object = match (self.chat, self.stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        let mut msg = json!({"id":self.id,"object":object,"created":self.created,"model":self.a.model,"choices":choice.into_iter().collect::<Vec<_>>()});
        if self.include_usage || usage.is_some() {
            msg["usage"] = usage.unwrap_or(Value::Null);
        }
        msg
    }
    async fn event(&mut self) -> Option<Event> {
        let data = match std::mem::replace(&mut self.phase, Phase::End) {
            Phase::Role => {
                self.phase = Phase::Content;
                self.packet(Some(json!({"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null,"logprobs":null})),None)
            }
            Phase::Content => {
                let (text, finish, scores) = if let Some(part) = self.next().await {
                    self.phase = Phase::Content;
                    (part, Value::Null, Value::Null)
                } else {
                    match self.finish().await {
                        Ok((reason, usage, scores)) => {
                            self.phase = if self.include_usage {
                                Phase::Usage(usage)
                            } else {
                                Phase::Done
                            };
                            (String::new(), json!(reason), scores)
                        }
                        Err(e) => return Some(Event::default().data(e.body().to_string())),
                    }
                };
                let mut choice = json!({"index":0,"finish_reason":finish,"logprobs":scores});
                if self.chat {
                    choice["delta"] = if text.is_empty() {
                        json!({})
                    } else {
                        json!({"content":text})
                    };
                } else {
                    choice["text"] = json!(text);
                }
                self.packet(Some(choice), None)
            }
            Phase::Usage(u) => {
                self.phase = Phase::Done;
                self.packet(None, Some(u))
            }
            Phase::Done => return Some(Event::default().data("[DONE]")),
            Phase::End => return None,
        };
        Some(Event::default().data(data.to_string()))
    }
}

/// Serve a local client or a replica router. The caller joins the workers.
pub async fn serve(
    listener: TcpListener,
    client: Client,
    model: String,
    key: Option<String>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let app = App::new(client.clone(), model, key);
    let listener = transport::Limited::new(listener, app.clone());
    let (tx, rx) = tokio::sync::oneshot::channel();
    let owner = client.clone();
    let server = axum::serve(listener, routes(app)).with_graceful_shutdown(async move {
        shutdown.await;
        owner.shutdown();
        let _ = tx.send(());
    });
    let serve = std::future::IntoFuture::into_future(server);
    tokio::pin!(serve);
    tokio::select! {
    result=&mut serve=>{client.shutdown();result},
    _=rx=>{
    match timeout(Duration::from_secs(30),serve).await{
    Ok(result)=>result,
    Err(_)=>{client.abort();Err(std::io::Error::new(std::io::ErrorKind::TimedOut,"drain deadline exceeded"))}
    }
    }
    }
}
