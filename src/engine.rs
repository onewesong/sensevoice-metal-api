use crate::{ApiError, Result};
use axum::http::StatusCode;
use serde::Serialize;
use std::{
    ffi::{CStr, CString, c_char, c_void},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::{Arc, RwLock, mpsc},
    time::{Duration, Instant},
};
use tempfile::NamedTempFile;
use tokio::sync::oneshot;

#[derive(Clone, Copy, Default)]
pub enum Language {
    #[default]
    Auto,
    Zh,
    Yue,
    En,
    Ja,
    Ko,
}

impl Language {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "zh" => Ok(Self::Zh),
            "yue" => Ok(Self::Yue),
            "en" => Ok(Self::En),
            "ja" => Ok(Self::Ja),
            "ko" => Ok(Self::Ko),
            _ => Err(ApiError::bad(
                "Language must be auto, zh, yue, en, ja, or ko.",
            )),
        }
    }

    fn native(self) -> &'static CStr {
        match self {
            Self::Auto => c"auto",
            Self::Zh => c"zh",
            Self::Yue => c"yue",
            Self::En => c"en",
            Self::Ja => c"ja",
            Self::Ko => c"ko",
        }
    }
}

#[derive(Clone, Copy)]
pub struct Options {
    pub language: Language,
    pub itn: bool,
    pub include_tags: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            language: Language::Auto,
            itn: true,
            include_tags: false,
        }
    }
}

#[derive(Serialize)]
pub struct Segment {
    start: f64,
    end: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<Tags>,
}

#[derive(Default, Serialize)]
pub struct Tags {
    language: Option<String>,
    emotion: Option<String>,
    events: Vec<String>,
}

#[derive(Clone, Copy)]
enum Phase {
    Unloaded,
    Loading,
    Ready,
    Failed,
}

#[derive(Serialize)]
pub struct ModelStatus {
    id: &'static str,
    backend: Option<&'static str>,
    status: &'static str,
}

type Reply = Result<Vec<Segment>>;
struct Job {
    options: Options,
    pcm: NamedTempFile,
    reply: oneshot::Sender<Reply>,
}

#[derive(Clone)]
pub struct Engine {
    queue: mpsc::SyncSender<Job>,
    phase: Arc<RwLock<Phase>>,
}

pub fn unavailable() -> ApiError {
    ApiError(
        StatusCode::SERVICE_UNAVAILABLE,
        "worker_unavailable",
        "The inference worker is unavailable.",
    )
}

impl Engine {
    pub fn start(path: PathBuf, idle: Duration) -> std::io::Result<Self> {
        let (queue, receiver) = mpsc::sync_channel(8);
        let phase = Arc::new(RwLock::new(Phase::Unloaded));
        let worker_phase = phase.clone();
        std::thread::Builder::new()
            .name("sensevoice-inference".into())
            .spawn(move || run(receiver, &worker_phase, &path, idle))?;
        Ok(Self { queue, phase })
    }

    pub fn submit(&self, options: Options, pcm: NamedTempFile) -> Result<oneshot::Receiver<Reply>> {
        let (reply, receiver) = oneshot::channel();
        self.queue
            .try_send(Job {
                options,
                pcm,
                reply,
            })
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => ApiError::busy(),
                mpsc::TrySendError::Disconnected(_) => unavailable(),
            })?;
        Ok(receiver)
    }

    pub fn status(&self) -> ModelStatus {
        let (status, backend) = match *self.phase.read().unwrap() {
            Phase::Unloaded => ("unloaded", None),
            Phase::Loading => ("loading", None),
            Phase::Ready => ("ready", Some("Metal")),
            Phase::Failed => ("failed", None),
        };
        ModelStatus {
            id: "sensevoice-small",
            status,
            backend,
        }
    }
}

fn run(queue: mpsc::Receiver<Job>, phase: &RwLock<Phase>, path: &Path, idle: Duration) {
    let mut model = None;
    let mut last_finished = Instant::now();
    loop {
        let job = if model.is_some() {
            match queue.recv_timeout(idle.saturating_sub(last_finished.elapsed())) {
                Ok(job) => job,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    drop(model.take());
                    *phase.write().unwrap() = Phase::Unloaded;
                    eprintln!("SenseVoice Metal model unloaded after idle timeout");
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match queue.recv() {
                Ok(job) => job,
                Err(_) => break,
            }
        };

        if job.reply.is_closed() {
            continue;
        }
        if model.is_none() {
            *phase.write().unwrap() = Phase::Loading;
            let load_start = Instant::now();
            match Model::load(path) {
                Ok(loaded) => {
                    model = Some(loaded);
                    *phase.write().unwrap() = Phase::Ready;
                    eprintln!(
                        "SenseVoice model loaded with Metal in {:.3}s",
                        load_start.elapsed().as_secs_f64()
                    );
                }
                Err(error) => {
                    *phase.write().unwrap() = Phase::Failed;
                    eprintln!("{}", error.2);
                    let _ = job.reply.send(Err(error));
                    continue;
                }
            }
        }
        let started = Instant::now();
        let result = model.as_ref().unwrap().infer(job.pcm.path(), job.options);
        last_finished = Instant::now();
        eprintln!(
            "SenseVoice inference finished in {:.3}s",
            started.elapsed().as_secs_f64()
        );
        let _ = job.reply.send(result);
    }
}

type Callback =
    unsafe extern "C" fn(*mut c_void, usize, usize, *const c_char, *const *const c_char, usize);

unsafe extern "C" {
    fn sv_load(path: *const c_char, error: *mut *const c_char) -> *mut c_void;
    fn sv_free(model: *mut c_void);
    fn sv_infer(
        model: *mut c_void,
        pcm: *const c_char,
        language: *const c_char,
        itn: bool,
        callback: Callback,
        output: *mut c_void,
    ) -> i32;
}

// The worker owns this handle and never moves it to another thread.
struct Model(NonNull<c_void>);

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { sv_free(self.0.as_ptr()) };
    }
}

fn native_path(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "invalid_path",
            "The configured local path contains a NUL byte.",
        )
    })
}

impl Model {
    fn load(path: &Path) -> Result<Self> {
        let path = native_path(path)?;
        let mut error = std::ptr::null();
        // The bridge uses static strings for load errors.
        let model = unsafe { sv_load(path.as_ptr(), &mut error) };
        NonNull::new(model).map(Self).ok_or_else(|| {
            let message = if error.is_null() {
                "SenseVoice could not load the Metal model."
            } else {
                unsafe { CStr::from_ptr(error) }
                    .to_str()
                    .unwrap_or("SenseVoice could not load the Metal model.")
            };
            ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_load_failed",
                message,
            )
        })
    }

    fn infer(&self, pcm: &Path, options: Options) -> Reply {
        let pcm = native_path(pcm)?;
        let mut segments: Vec<Segment> = Vec::new();
        let status = unsafe {
            sv_infer(
                self.0.as_ptr(),
                pcm.as_ptr(),
                options.language.native().as_ptr(),
                options.itn,
                receive_segment,
                (&mut segments as *mut Vec<Segment>).cast(),
            )
        };
        if status != 0 {
            return Err(ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference_failed",
                "SenseVoice inference failed. Check the server logs.",
            ));
        }
        Ok(segments)
    }
}

unsafe extern "C" fn receive_segment(
    output: *mut c_void,
    start: usize,
    end: usize,
    text: *const c_char,
    markers: *const *const c_char,
    count: usize,
) {
    // Pointers are valid for this call and owned by the bridge. Copy before returning.
    let output = unsafe { &mut *output.cast::<Vec<Segment>>() };
    let text = unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .trim()
        .to_owned();
    let mut tags = Tags::default();
    if count > 0 {
        for &marker in unsafe { std::slice::from_raw_parts(markers, count) } {
            if let Ok(marker) = unsafe { CStr::from_ptr(marker) }.to_str() {
                let label = &marker[2..marker.len() - 2];
                match label {
                    "zh" | "yue" | "en" | "ja" | "ko" | "nospeech" => {
                        tags.language = Some(label.into())
                    }
                    "ANGRY" | "DISGUSTED" | "EMO_UNKNOWN" | "FEARFUL" | "HAPPY" | "NEUTRAL"
                    | "OTHER" | "SAD" | "SURPRISED" => tags.emotion = Some(label.into()),
                    "Applause" | "Breath" | "Cough" | "Cry" | "Event_UNK" | "Laughter" | "BGM"
                    | "GBG" | "Speech_Noise" | "Speech" | "Sing" | "Sneeze"
                        if !tags.events.iter().any(|event| event == label) =>
                    {
                        tags.events.push(label.into());
                    }
                    _ => {}
                }
            }
        }
    }
    output.push(Segment {
        start: start as f64 / 16000.0,
        end: end as f64 / 16000.0,
        text: Some(text),
        tags: Some(tags),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_model_is_a_service_unavailable_error() {
        let directory = tempfile::tempdir().unwrap();
        let Err(error) = Model::load(&directory.path().join("missing.gguf")) else {
            panic!("missing model was accepted");
        };
        assert_eq!(error.0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.1, "model_load_failed");
    }
}
