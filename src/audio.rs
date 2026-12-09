use crate::{
    ApiError, Result,
    engine::{Language, Options},
};
use axum::{
    extract::{
        Multipart,
        multipart::{Field, MultipartError},
    },
    http::StatusCode,
};
use std::{path::Path, process::Stdio, time::Duration};
use tempfile::NamedTempFile;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
};

pub const MAX_UPLOAD: usize = 100 * 1024 * 1024;
const MAX_PCM: u64 = 60 * 60 * 16000 * 2;

fn size_error() -> ApiError {
    ApiError(
        StatusCode::PAYLOAD_TOO_LARGE,
        "file_too_large",
        "Upload must be at most 100 MiB.",
    )
}

fn multipart_error(error: MultipartError) -> ApiError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        size_error()
    } else {
        ApiError::bad("Malformed multipart body.")
    }
}

fn invalid_audio() -> ApiError {
    ApiError(
        StatusCode::UNPROCESSABLE_ENTITY,
        "invalid_audio",
        "FFmpeg could not decode a nonempty audio stream.",
    )
}

async fn value(field: &mut Field<'_>) -> Result<String> {
    let mut bytes = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
        if bytes.len() + chunk.len() > 16 {
            return Err(ApiError::bad("Option value is too long."));
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes).map_err(|_| ApiError::bad("Options must be valid UTF-8."))
}

fn boolean(value: &str) -> Result<bool> {
    value
        .parse()
        .map_err(|_| ApiError::bad("Boolean options must be true or false."))
}

fn format(header: &[u8]) -> Result<&'static str> {
    let demuxer = if matches!(header.get(..4), Some(b"RIFF" | b"RF64" | b"BW64"))
        && header.get(8..12) == Some(b"WAVE")
    {
        "wav"
    } else if header.starts_with(b"fLaC") {
        "flac"
    } else if header.get(4..8) == Some(b"ftyp") {
        "mov"
    } else if header.starts_with(b"ID3")
        || (header.len() >= 2 && header[0] == 0xff && header[1] & 0xe6 == 0xe2)
    {
        "mp3"
    } else {
        return Err(ApiError(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_audio",
            "Expected WAV, MP3, M4A, or FLAC audio.",
        ));
    };
    Ok(demuxer)
}

async fn upload(field: &mut Field<'_>) -> Result<(NamedTempFile, &'static str)> {
    let temp = NamedTempFile::new().map_err(ApiError::io)?;
    let mut file = tokio::fs::File::from_std(temp.reopen().map_err(ApiError::io)?);
    let mut total = 0;
    let mut header = Vec::with_capacity(12);
    while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
        total += chunk.len();
        if total > MAX_UPLOAD {
            return Err(size_error());
        }
        let missing = 12 - header.len();
        header.extend_from_slice(&chunk[..missing.min(chunk.len())]);
        file.write_all(&chunk).await.map_err(ApiError::io)?;
    }
    file.flush().await.map_err(ApiError::io)?;
    if total == 0 {
        return Err(invalid_audio());
    }
    Ok((temp, format(&header)?))
}

async fn decode(input: &Path, format: &str) -> Result<NamedTempFile> {
    let temp = NamedTempFile::new().map_err(ApiError::io)?;
    let mut file = tokio::fs::File::from_std(temp.reopen().map_err(ApiError::io)?);
    // Read one additional sample so an exact 60-minute file is accepted.
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-f",
            format,
            "-i",
        ])
        .arg(input)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(ApiError::io)?;
    let stdout = child.stdout.take().expect("piped stdout");
    let count = tokio::io::copy(&mut stdout.take(MAX_PCM + 2), &mut file)
        .await
        .map_err(ApiError::io)?;
    if count > MAX_PCM {
        let _ = child.kill().await;
        return Err(ApiError(
            StatusCode::PAYLOAD_TOO_LARGE,
            "audio_too_long",
            "Decoded audio must be at most 60 minutes.",
        ));
    }
    let status = child.wait().await.map_err(ApiError::io)?;
    if !status.success() || count == 0 || count % 2 != 0 {
        return Err(invalid_audio());
    }
    file.flush().await.map_err(ApiError::io)?;
    Ok(temp)
}

pub async fn prepare(mut multipart: Multipart) -> Result<(Options, NamedTempFile)> {
    let work = async {
        let mut options = Options::default();
        let mut seen = [false; 4];
        let mut input = None;
        while let Some(mut field) = multipart.next_field().await.map_err(multipart_error)? {
            let index = match field.name() {
                Some("file") => 0,
                Some("language") => 1,
                Some("itn") => 2,
                Some("include_tags") => 3,
                _ => return Err(ApiError::bad("Unexpected multipart field.")),
            };
            if std::mem::replace(&mut seen[index], true) {
                return Err(ApiError::bad("Duplicate multipart field."));
            }
            match index {
                0 => input = Some(upload(&mut field).await?),
                1 => options.language = Language::parse(&value(&mut field).await?)?,
                2 => options.itn = boolean(&value(&mut field).await?)?,
                3 => options.include_tags = boolean(&value(&mut field).await?)?,
                _ => unreachable!(),
            }
        }
        let (input, format) = input.ok_or_else(|| ApiError::bad("The file field is required."))?;
        Ok((options, decode(input.path(), format).await?))
    };
    tokio::time::timeout(Duration::from_secs(180), work)
        .await
        .map_err(|_| {
            ApiError(
                StatusCode::REQUEST_TIMEOUT,
                "audio_timeout",
                "Upload or audio decoding exceeded 180 seconds.",
            )
        })?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_mpeg_layer_three_frames_without_id3() {
        assert_eq!(format(&[0xff, 0xfb, 0x90, 0x64]).unwrap(), "mp3");
        assert_eq!(
            format(&[0xff, 0xf1, 0x50, 0x80]).unwrap_err().0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
    }
}
