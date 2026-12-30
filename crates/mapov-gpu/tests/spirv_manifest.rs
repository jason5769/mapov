//! Guards the committed SPIR-V against going stale (no Vulkan SDK needed).
//!
//! Fails when a `shaders/*.comp` source was added, removed or edited without running
//! `cargo xtask shaders`, when a `.spv` was modified by hand, or when a compiled shader is
//! not registered in `mapov_gpu::shaders::ALL`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

const FIX: &str = "run `cargo xtask shaders` and commit the result";

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn normalize_newlines(bytes: &[u8]) -> Vec<u8> {
    String::from_utf8_lossy(bytes)
        .replace("\r\n", "\n")
        .into_bytes()
}

/// source file name -> (source hash, spv hash)
fn read_manifest() -> BTreeMap<String, (String, String)> {
    let text = fs::read_to_string(crate_dir().join("spirv/manifest.txt"))
        .unwrap_or_else(|e| panic!("cannot read spirv/manifest.txt ({e}); {FIX}"));
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(f.len(), 3, "malformed manifest line `{l}`; {FIX}");
            (f[0].to_owned(), (f[1].to_owned(), f[2].to_owned()))
        })
        .collect()
}

fn shader_sources(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".comp"))
        .collect();
    names.sort();
    names
}

#[test]
fn committed_spirv_matches_shader_sources() {
    let shaders_dir = crate_dir().join("../../shaders");
    let manifest = read_manifest();

    let sources = shader_sources(&shaders_dir);
    let listed: Vec<String> = manifest.keys().cloned().collect();
    assert_eq!(
        sources, listed,
        "shader sources and manifest disagree; {FIX}"
    );

    for (source, (src_hash, spv_hash)) in &manifest {
        let src = fs::read(shaders_dir.join(source))
            .unwrap_or_else(|e| panic!("cannot read shaders/{source}: {e}"));
        assert_eq!(
            &sha256_hex(&normalize_newlines(&src)),
            src_hash,
            "`{source}` changed since its SPIR-V was generated; {FIX}"
        );
        let stem = source.trim_end_matches(".comp");
        let spv = fs::read(crate_dir().join(format!("spirv/{stem}.spv")))
            .unwrap_or_else(|e| panic!("missing spirv/{stem}.spv ({e}); {FIX}"));
        assert_eq!(
            &sha256_hex(&spv),
            spv_hash,
            "spirv/{stem}.spv was modified; {FIX}"
        );

        let registered = mapov_gpu::shaders::ALL.iter().find(|s| s.name == stem);
        let registered = registered.unwrap_or_else(|| {
            panic!("`{stem}` is compiled but not listed in mapov_gpu::shaders::ALL")
        });
        assert_eq!(
            registered.spirv,
            spv.as_slice(),
            "embedded `{stem}` differs from file"
        );
    }
}
