use std::{env, process::Command};
fn main() {
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    println!("cargo:rerun-if-changed=src/bridge.c");
    let out = env::var("OUT_DIR").unwrap();
    assert!(Command::new(env::var("CC").unwrap_or_else(|_| "cc".into()))
        .args([
            "-O2",
            "-fPIC",
            "-c",
            "src/bridge.c",
            "-o",
            &format!("{out}/bridge.o")
        ])
        .status()
        .unwrap()
        .success());
    assert!(Command::new("ar")
        .args([
            "rcs",
            &format!("{out}/libbridge.a"),
            &format!("{out}/bridge.o")
        ])
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=bridge");
    println!("cargo:rustc-link-lib=dl");
}
