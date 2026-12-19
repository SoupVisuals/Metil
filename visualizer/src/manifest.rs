//! Invalidate cached results independently of the binary wire formats.
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

const FILE: &str = "manifest.json";
const PRIOR_SYSTEM: &str = "5132045df7da7414c22709d4c3f02a23fd72a236d7ecf07f535e17eb45f2ea5c";

#[derive(Clone, Copy, PartialEq)]
pub enum Cache {
    Local,
    System,
}

impl Cache {
    pub fn prepare(self, dir: &Path) -> io::Result<()> {
        let mut current = json!({"schema":1,"analysis":env!("METIL_ANALYSIS")});
        match self {
            Self::Local => {
                current["local"] = json!(env!("METIL_LOCAL"));
                current["mood"] = json!(env!("METIL_MOOD"));
            }
            Self::System => current["system"] = json!(env!("METIL_SYSTEM")),
        }
        self.reconcile(dir, &current)
    }

    fn reconcile(self, dir: &Path, current: &Value) -> io::Result<()> {
        fs::create_dir_all(dir)?;
        let path = dir.join(FILE);
        let read = || -> io::Result<Value> {
            match fs::read(&path) {
                Ok(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or(Value::Null)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Value::Null),
                Err(e) => Err(e),
            }
        };
        if read()? == *current {
            return Ok(());
        }
        // Serialize migrations. Never trust a partially purged directory.
        let lock = fs::File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join(".manifest.lock"))?;
        lock.try_lock()?;
        let old = read()?;
        if old == *current {
            return Ok(());
        }
        // The two-tier policy still reads the preceding fingerprint/Track
        // format. Only migrate this specific revision with identical analysis.
        let compatible = self == Self::System && old["system"] == PRIOR_SYSTEM;
        let reset = old["schema"] != current["schema"]
            || old["local"] != current["local"]
            || (!compatible && old["system"] != current["system"]);
        let audio = reset || old["analysis"] != current["analysis"];
        let mood = reset || old["mood"] != current["mood"];
        let mut removed = 0;
        for item in fs::read_dir(dir)? {
            let item = item?;
            if !item.file_type()?.is_file() {
                continue;
            }
            let path = item.path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let extension = path.extension().and_then(|s| s.to_str());
            let stale = match self {
                Self::System => {
                    audio
                        && extension == Some("bin")
                        && stem.len() == 20
                        && stem.bytes().all(|c| c.is_ascii_digit())
                }
                Self::Local => {
                    local_key(stem)
                        && ((audio && extension == Some("bin"))
                            || (mood && extension == Some("mert")))
                }
            };
            if stale {
                fs::remove_file(path)?;
                removed += 1;
            }
        }
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        writeln!(tmp, "{current:#}")?;
        tmp.as_file().sync_all()?;
        tmp.persist(path)?;
        if removed > 0 {
            eprintln!(
                "Removed {removed} outdated Metil cache files in {}",
                dir.display()
            );
        }
        Ok(())
    }
}

fn local_key(stem: &str) -> bool {
    let Some((hash, format)) = stem.split_once('-') else {
        return false;
    };
    hash.len() == 64
        && hash.bytes().all(|c| c.is_ascii_hexdigit())
        && matches!(format, "44100-1" | "44100-2" | "48000-1" | "48000-2")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_cleanup_is_selective_and_idempotent() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let track = dir.join(format!("{}-48000-2.bin", "a".repeat(64)));
        let mood = track.with_extension("mert");
        let other = dir.join("notes.bin");
        let manifest = dir.join(FILE);
        for path in [&track, &mood, &other] {
            fs::write(path, b"old").unwrap();
        }
        let prepare = || Cache::Local.prepare(dir).unwrap();
        prepare();
        assert!(!track.exists() && !mood.exists());
        let current: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
        for (field, keep_audio, keep_mood) in [
            ("", true, true),
            ("mood", true, false),
            ("analysis", false, true),
            ("local", false, false),
        ] {
            fs::write(&track, b"pcm").unwrap();
            fs::write(&mood, b"mert").unwrap();
            let mut old = current.clone();
            if !field.is_empty() {
                old[field] = json!("obsolete");
            }
            fs::write(&manifest, old.to_string()).unwrap();
            prepare();
            assert_eq!(track.exists(), keep_audio);
            assert_eq!(mood.exists(), keep_mood);
        }
        fs::write(&manifest, b"{").unwrap();
        fs::write(&track, b"stale").unwrap();
        prepare();
        assert!(!track.exists());
        assert_eq!(fs::read(other).unwrap(), b"old");
    }

    #[test]
    fn system_revision_and_failed_migration() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("00000000000000000042.bin");
        let manifest = dir.path().join(FILE);
        Cache::System.prepare(dir.path()).unwrap();
        fs::write(&path, b"chunk").unwrap();
        Cache::System.prepare(dir.path()).unwrap();
        assert!(path.exists());
        let mut old: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
        old["system"] = json!(PRIOR_SYSTEM);
        fs::write(&manifest, old.to_string()).unwrap();
        Cache::System.prepare(dir.path()).unwrap();
        assert!(path.exists());
        old["system"] = json!("old");
        fs::write(&manifest, old.to_string()).unwrap();
        let lock = fs::File::options()
            .write(true)
            .open(dir.path().join(".manifest.lock"))
            .unwrap();
        lock.try_lock().unwrap();
        assert!(Cache::System.prepare(dir.path()).is_err());
        assert!(path.exists());
        drop(lock);
        Cache::System.prepare(dir.path()).unwrap();
        assert!(!path.exists());
    }
}
