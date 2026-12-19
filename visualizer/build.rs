use std::fs;

fn fingerprint(name: &str, files: &[&str]) {
    let mut hash = blake3::Hasher::new();
    for path in files {
        println!("cargo:rerun-if-changed={path}");
        let source = fs::read_to_string(path).unwrap().replace("\r\n", "\n");
        hash.update(path.as_bytes());
        hash.update(source.as_bytes());
    }
    println!("cargo:rustc-env=METIL_{name}={}", hash.finalize().to_hex());
}

fn main() {
    fingerprint(
        "ANALYSIS",
        &[
            "../src/lib.rs",
            "../src/fft.rs",
            "../src/music.rs",
            "../src/music/correlation.rs",
            "../src/onset.rs",
            "../src/cache.rs",
            "../src/cache/context.rs",
        ],
    );
    fingerprint("LOCAL", &["src/player.rs"]);
    fingerprint("MOOD", &["src/mood.rs"]);
    fingerprint(
        "SYSTEM",
        &[
            "src/capture.rs",
            "src/system_cache.rs",
            "src/system_cache/background.rs",
            "src/system_cache/retention.rs",
        ],
    );
}
