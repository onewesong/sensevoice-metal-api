use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=SENSEVOICE_SOURCE");
    println!("cargo:rerun-if-env-changed=SENSEVOICE_BUILD");
    println!("cargo:rerun-if-changed=native/bridge.cpp");
    let source =
        PathBuf::from(env::var_os("SENSEVOICE_SOURCE").unwrap_or(".deps/SenseVoice.cpp".into()))
            .canonicalize()
            .expect("SenseVoice source missing. Run make bootstrap.");
    let build = PathBuf::from(env::var_os("SENSEVOICE_BUILD").unwrap_or(".deps/build".into()))
        .canonicalize()
        .expect("SenseVoice build missing. Run make bootstrap.");
    let libraries = build.join("lib");
    println!(
        "cargo:rerun-if-changed={}",
        libraries.join("libsense-voice-core.a").display()
    );
    let target = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let headers = source.join("sense-voice/csrc");
    let status = Command::new("clang++")
        .args([
            "-std=c++17",
            "-O2",
            "-Wno-deprecated-declarations",
            "-c",
            "native/bridge.cpp",
            "-I",
        ])
        .arg(&headers)
        .arg("-I")
        .arg(headers.join("third-party/ggml/include"))
        .arg("-o")
        .arg(target.join("bridge.o"))
        .status()
        .expect("run clang++");
    assert!(status.success(), "compile SenseVoice bridge");
    assert!(
        Command::new("ar")
            .arg("rcs")
            .arg(target.join("libsv_bridge.a"))
            .arg(target.join("bridge.o"))
            .status()
            .expect("run ar")
            .success()
    );
    println!("cargo:rustc-link-search=native={}", target.display());
    println!("cargo:rustc-link-search=native={}", libraries.display());
    for lib in [
        "static=sv_bridge",
        "static=sense-voice-core",
        "dylib=ggml",
        "dylib=ggml-base",
        "dylib=c++",
    ] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", libraries.display());
}
