use std::fs;
use std::path::Path;

#[test]
fn public_api_exports_match_snapshot() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lib_src = fs::read_to_string(manifest_dir.join("src/lib.rs")).unwrap();
    let expected = fs::read_to_string(manifest_dir.join("api_snapshot.txt")).unwrap();

    let mut actual_exports: Vec<&str> = lib_src
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("pub ") && !line.starts_with("pub("))
        .collect();
    actual_exports.sort_unstable();

    for line in &actual_exports {
        assert!(
            !line.starts_with("pub mod "),
            "unexpected pub mod export in lib.rs: {line}"
        );
    }

    let mut expected_exports: Vec<&str> = expected
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    expected_exports.sort_unstable();

    assert_eq!(actual_exports, expected_exports);
}
