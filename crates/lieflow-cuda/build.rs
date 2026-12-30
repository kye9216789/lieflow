use std::{env, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    let out = env::var("OUT_DIR").unwrap();
    let mut archive = Command::new("ar");
    archive.args(["rcs", &format!("{out}/libbridge.a")]);
    let mut files = vec!["bridge"];
    if env::var_os("CARGO_FEATURE_PYO3").is_some() {
        files.push("xla_ffi");
    }
    for file in files {
        let source = format!("src/{file}.c");
        let object = format!("{out}/{file}.o");
        println!("cargo:rerun-if-changed={source}");
        assert!(Command::new(env::var("CC").unwrap_or_else(|_| "cc".into()))
            .args(["-std=gnu11", "-O2", "-fPIC", "-c", &source, "-o", &object])
            .status()
            .unwrap()
            .success());
        archive.arg(object);
    }
    assert!(archive.status().unwrap().success());
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=bridge");
    println!("cargo:rustc-link-lib=dl");
}
