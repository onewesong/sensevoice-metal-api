"""Exercise the standalone API against an existing speech sample and real Metal."""
import concurrent.futures
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

TRANSCRIPTIONS = "/v1/audio/transcriptions"
ANALYSIS = "/v1/audio/analysis"
IDLE_SECONDS = 3


def request(base, path, audio=None, options=None):
    req = urllib.request.Request(base + path)
    if audio is not None:
        boundary = "sensevoice-smoke-test-boundary"
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        fields = b"".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            for name, value in (options or {}).items()
        )
        req.data = (fields + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                    f'filename="fixture"\r\n\r\n'.encode() + audio + f'\r\n--{boundary}--\r\n'.encode())
    start = time.monotonic()
    try:
        response = urllib.request.urlopen(req, timeout=180)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.code, json.load(response), time.monotonic() - start


def expect(result, status, error=None):
    code, body, elapsed = result
    assert code == status, (code, body)
    if error:
        assert body["error"]["code"] == error and body["error"]["message"], body
    return body, elapsed


def wait_for(base, status, server):
    for _ in range(200):
        assert server.poll() is None, f"API exited with {server.returncode}"
        try:
            model, _ = expect(request(base, "/v1/models"), 200)
            if model["status"] == status:
                return model
        except urllib.error.URLError:
            pass
        time.sleep(0.05)
    raise AssertionError(f"Model did not reach {status}")


def smoke(base, server, sample, directory):
    fixture = sample.read_bytes()
    assert wait_for(base, "unloaded", server)["backend"] is None
    assert expect(request(base, "/healthz"), 200)[0] == {"status": "ok"}
    expect(request(base, TRANSCRIPTIONS, b"arbitrary data"), 415, "unsupported_audio")
    expect(request(base, TRANSCRIPTIONS, fixture, {"language": "invalid"}), 400, "invalid_request")
    expect(request(base, ANALYSIS, b"RIFF\0\0\0\0WAVEcorrupt"), 422, "invalid_audio")

    long_file = directory / "long.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                    "-t", "3600.1", str(long_file)], check=True)
    expect(request(base, ANALYSIS, long_file.read_bytes()), 413, "audio_too_long")
    expect(request(base, ANALYSIS, b"\0" * (100 * 1024 * 1024 + 1)), 413, "file_too_large")
    assert wait_for(base, "unloaded", server)["backend"] is None

    transcript, cold = expect(request(base, TRANSCRIPTIONS, fixture, {"include_tags": "true"}), 200)
    analysis, warm = expect(request(base, ANALYSIS, fixture), 200)
    print(f"cold transcription={cold:.3f}s, warm analysis={warm:.3f}s", flush=True)
    assert transcript["text"].strip()
    assert analysis["segments"] and all("text" not in segment for segment in analysis["segments"])
    assert any(segment["tags"]["language"] and segment["tags"]["emotion"] and segment["tags"]["events"]
               for segment in analysis["segments"]), analysis
    assert [{"start": s["start"], "end": s["end"], "tags": s["tags"]} for s in transcript["segments"]] == analysis["segments"]
    assert wait_for(base, "ready", server)["backend"] == "Metal"
    print("Metal, emitted tags, upload/duration limits, and JSON errors verified", flush=True)

    start = analysis["segments"][0]["start"]
    for fmt, codec in [("mp3", "libmp3lame"), ("m4a", "aac"), ("flac", "flac")]:
        converted = directory / f"delayed.{fmt}"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(sample), "-af", "adelay=2000:all=1",
                        "-c:a", codec, str(converted)], check=True)
        delayed, _ = expect(request(base, ANALYSIS, converted.read_bytes()), 200)
        delta = delayed["segments"][0]["start"] - start
        assert 1.8 <= delta <= 2.2, (fmt, delta)
        print(f"{fmt} VAD offset increased by {delta:.3f}s for 2s of added silence", flush=True)

    assert wait_for(base, "unloaded", server)["backend"] is None
    # Hold the worker with a long request and leave the upload slots free while probing its queue.
    repeated = directory / "repeated.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "39", "-i", str(sample),
                    "-c:a", "flac", str(repeated)], check=True)
    with concurrent.futures.ThreadPoolExecutor(9) as pool:
        active = pool.submit(request, base, ANALYSIS, repeated.read_bytes())
        wait_for(base, "loading", server)
        queued = [pool.submit(request, base, ANALYSIS if i % 2 else TRANSCRIPTIONS, fixture)
                  for i in range(8)]
        time.sleep(0.5)
        for _ in range(5):
            expect(request(base, TRANSCRIPTIONS, fixture), 503, "queue_full")
        assert wait_for(base, "ready", server)["backend"] == "Metal"
        time.sleep(IDLE_SECONDS)
        assert not active.done() and all(not pending.done() for pending in queued)
        assert wait_for(base, "ready", server)["backend"] == "Metal"
        expect(active.result(), 200)
        for pending in queued:
            expect(pending.result(), 200)
    print("Mixed endpoints: one active, eight queued, five JSON 503 responses", flush=True)
    assert wait_for(base, "unloaded", server)["backend"] is None
    _, reloaded = expect(request(base, TRANSCRIPTIONS, fixture), 200)
    assert wait_for(base, "ready", server)["backend"] == "Metal"
    print(f"Idle unload and reload verified, reload request={reloaded:.3f}s", flush=True)


def main():
    sample = Path(sys.argv[1]).resolve()
    if not sample.is_file():
        raise SystemExit("Usage: make smoke SAMPLE=/path/to/real-speech.wav")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    address = f"127.0.0.1:{port}"
    env = dict(os.environ, SENSEVOICE_BIND=address, SENSEVOICE_IDLE_SECONDS=str(IDLE_SECONDS))
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        with (directory / "server.log").open("w+") as log:
            server = subprocess.Popen(["./target/release/sensevoice-metal-api"], env=env, stdout=log, stderr=log)
            try:
                smoke(f"http://{address}", server, sample, directory)
            except Exception:
                log.seek(0)
                print("Server log tail:", log.read()[-7000:], file=sys.stderr)
                raise
            finally:
                if server.poll() is None:
                    server.terminate()
                    server.wait(timeout=10)


if __name__ == "__main__":
    main()
