#!/usr/bin/env python3
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = ROOT / "crates" / "lieflow-core" / "src"


def check_forbid_unsafe(errors: list[str]) -> None:
    lib_rs = CORE_SRC / "lib.rs"
    text = lib_rs.read_text(encoding="utf-8")
    if "#![forbid(unsafe_code)]" not in text:
        errors.append("crates/lieflow-core/src/lib.rs must contain #![forbid(unsafe_code)]")


def check_no_pub_mod(errors: list[str]) -> None:
    lib_rs = CORE_SRC / "lib.rs"
    text = lib_rs.read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*pub\s+mod\b", text):
        errors.append("crates/lieflow-core/src/lib.rs must not expose pub mod")


def check_non_exhaustive_error(errors: list[str]) -> None:
    error_rs = CORE_SRC / "error.rs"
    text = error_rs.read_text(encoding="utf-8")
    pattern = re.compile(
        r"#\[non_exhaustive\](?:\s*#\[[^\]]+\])*\s*pub\s+enum\s+LieError\b",
        re.MULTILINE,
    )
    if not pattern.search(text):
        errors.append("LieError in crates/lieflow-core/src/error.rs must be #[non_exhaustive]")


def check_release_strip_none(errors: list[str]) -> None:
    cargo_toml = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r"(?ms)^\[profile\.release\](.*?)(?:^\[|\Z)", cargo_toml)
    if not match or not re.search(r'(?m)^\s*strip\s*=\s*"none"\s*$', match.group(1)):
        errors.append('Cargo.toml [profile.release] must set strip = "none"')


def check_faer_isolation(errors: list[str]) -> None:
    for path in sorted(CORE_SRC.rglob("*.rs")):
        rel = path.relative_to(CORE_SRC)
        is_linalg = rel.parts[0] == "linalg" or rel.name == "linalg.rs"
        if is_linalg:
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"\bfaer::|\buse\s+faer\b|\bextern\s+crate\s+faer\b", text):
            errors.append(f"faer usage outside linalg module in {path.relative_to(ROOT)}")


def main() -> int:
    errors: list[str] = []
    check_forbid_unsafe(errors)
    check_no_pub_mod(errors)
    check_non_exhaustive_error(errors)
    check_release_strip_none(errors)
    check_faer_isolation(errors)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("check_source.py: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
