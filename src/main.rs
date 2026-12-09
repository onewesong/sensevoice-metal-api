mod audio;
mod engine;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State, multipart::MultipartRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use engine::{Engine, Options, Segment};
use serde::Serialize;
use std::{env, net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};
use tokio::sync::Semaphore;

#[derive(Clone)]
struct App {
    engine: Engine,
    uploads: Arc<Semaphore>,
}

#[derive(Debug)]
struct ApiError(StatusCode, &'static str, &'static str);

type Result<T> = std::result::Result<T, ApiError>;

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        #[derive(Serialize)]
        struct Body {
            error: ErrorFields,
        }
        #[derive(Serialize)]
        struct ErrorFields {
            code: &'static str,
            message: &'static str,
        }
        (
            self.0,
            Json(Body {
                error: ErrorFields {
                    code: self.1,
                    message: self.2,
                },
            }),
        )
            .into_response()
    }
}

impl ApiError {
    fn bad(message: &'static str) -> Self {
        Self(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    fn busy() -> Self {
        Self(
            StatusCode::SERVICE_UNAVAILABLE,
            "queue_full",
            "The service is at capacity. Try again shortly.",
        )
    }

    fn io(error: std::io::Error) -> Self {
        eprintln!("Audio processing I/O: {error}");
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "audio_io",
            "Audio processing could not access a local resource.",
        )
    }
}

async fn health() -> Json<impl Serialize> {
    #[derive(Serialize)]
    struct Health {
        status: &'static str,
    }
    Json(Health { status: "ok" })
}

async fn models(State(app): State<App>) -> Json<engine::ModelStatus> {
    Json(app.engine.status())
}

async fn recognize(
    app: App,
    multipart: std::result::Result<Multipart, MultipartRejection>,
) -> Result<(Options, Vec<Segment>)> {
    let permit = app
        .uploads
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::busy())?;
    let (options, pcm) = audio::prepare(
        multipart.map_err(|_| ApiError::bad("Expected multipart/form-data with a boundary."))?,
    )
    .await?;
    let response = app.engine.submit(options, pcm)?;
    drop(permit);
    Ok((options, response.await.map_err(|_| engine::unavailable())??))
}

async fn transcribe(
    State(app): State<App>,
    multipart: std::result::Result<Multipart, MultipartRejection>,
) -> Result<Json<impl Serialize>> {
    #[derive(Serialize)]
    struct Transcript {
        text: String,
        segments: Vec<Segment>,
    }

    let (options, mut segments) = recognize(app, multipart).await?;
    let text = segments
        .iter()
        .filter_map(|segment| segment.text.as_deref())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if !options.include_tags {
        for segment in &mut segments {
            segment.tags = None;
        }
    }
    Ok(Json(Transcript { text, segments }))
}

async fn analyze(
    State(app): State<App>,
    multipart: std::result::Result<Multipart, MultipartRejection>,
) -> Result<Json<impl Serialize>> {
    #[derive(Serialize)]
    struct Analysis {
        segments: Vec<Segment>,
    }

    let (_, mut segments) = recognize(app, multipart).await?;
    for segment in &mut segments {
        segment.text = None;
    }
    Ok(Json(Analysis { segments }))
}

async fn not_found() -> ApiError {
    ApiError(
        StatusCode::NOT_FOUND,
        "not_found",
        "This route does not exist.",
    )
}

async fn wrong_method() -> ApiError {
    ApiError(
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        "This method is unavailable for the requested route.",
    )
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let address: SocketAddr = env::var("SENSEVOICE_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8080".to_owned())
        .parse()?;
    if !address.ip().is_loopback() {
        return Err("SENSEVOICE_BIND must be a loopback address".into());
    }
    let idle = env::var("SENSEVOICE_IDLE_SECONDS")
        .unwrap_or_else(|_| "900".to_owned())
        .parse()?;
    if idle == 0 {
        return Err("SENSEVOICE_IDLE_SECONDS must be positive".into());
    }
    let model = env::var_os("SENSEVOICE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/sense-voice-small-fp16.gguf"));
    let listener = tokio::net::TcpListener::bind(address).await?;
    let app = App {
        engine: Engine::start(model, Duration::from_secs(idle))?,
        uploads: Arc::new(Semaphore::new(9)),
    };
    let router = Router::new()
        .route("/healthz", get(health))
        .route("/v1/models", get(models))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/audio/analysis", post(analyze))
        .fallback(not_found)
        .method_not_allowed_fallback(wrong_method)
        .layer(DefaultBodyLimit::max(audio::MAX_UPLOAD + 64 * 1024))
        .with_state(app);
    eprintln!("Listening on http://{}", listener.local_addr()?);
    axum::serve(listener, router).await?;
    Ok(())
}
