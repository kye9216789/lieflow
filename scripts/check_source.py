#!/usr/bin/env python3
import ast
import io
from pathlib import Path
import re
import sys
import tokenize

ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = ROOT / "crates" / "lieflow-core" / "src"
CRATES_DIR = ROOT / "crates"
PYTHON_PKG_DIR = ROOT / "python" / "lieflow"
PYTHON_TESTS_DIR = ROOT / "tests" / "python"


def check_forbid_unsafe(errors: list[str]) -> None:
    targets = [
        ROOT / "crates" / "lieflow-core" / "src" / "lib.rs",
        ROOT / "crates" / "rtgeomdl-basis" / "src" / "lib.rs",
        ROOT / "crates" / "lieflow-wasm" / "src" / "lib.rs",
        ROOT / "crates" / "lieflow-py" / "src" / "lib.rs",
    ]
    for path in targets:
        if not path.exists():
            errors.append(f"missing required crate entrypoint: {path.relative_to(ROOT)}")
            continue
        text = path.read_text(encoding="utf-8")
        if "#![forbid(unsafe_code)]" not in text:
            errors.append(f"{path.relative_to(ROOT)} must contain #![forbid(unsafe_code)]")


def check_clippy_toml(errors: list[str]) -> None:
    clippy_toml = ROOT / "crates" / "lieflow-py" / "clippy.toml"
    if not clippy_toml.exists():
        errors.append("crates/lieflow-py/clippy.toml must exist")
        return
    text = clippy_toml.read_text(encoding="utf-8")
    for token in ("disallowed-methods", "as_slice", "as_slice_mut", "to_vec"):
        if token not in text:
            errors.append(f"crates/lieflow-py/clippy.toml must configure {token}")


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


def check_dependency_purity(errors: list[str]) -> None:
    for crate_name in ("lieflow-core", "rtgeomdl-basis"):
        toml_path = CRATES_DIR / crate_name / "Cargo.toml"
        text = toml_path.read_text(encoding="utf-8")
        for forbidden in ("pyo3", "numpy", "wasm-bindgen"):
            if re.search(rf"(?m)^\s*{re.escape(forbidden)}\b", text):
                errors.append(f"{toml_path.relative_to(ROOT)} must not depend on {forbidden}")

    wasm_toml = CRATES_DIR / "lieflow-wasm" / "Cargo.toml"
    if wasm_toml.exists():
        text = wasm_toml.read_text(encoding="utf-8")
        for forbidden in ("rayon", "faer", "pyo3", "numpy"):
            if re.search(rf"(?m)^\s*{re.escape(forbidden)}\b", text):
                errors.append(f"{wasm_toml.relative_to(ROOT)} must not depend on {forbidden}")


def find_rust_comment_line(text: str) -> int | None:
    i = 0
    n = len(text)
    line = 1
    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] in ("/", "*"):
            return line
        if ch == "r" and i + 1 < n and text[i + 1] in ("#", '"'):
            j = i + 1
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                j += 1
                closing = '"' + ("#" * hashes)
                end_idx = text.find(closing, j)
                if end_idx == -1:
                    break
                line += text[j:end_idx].count("\n")
                i = end_idx + len(closing)
                continue
        if ch == '"':
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "\n":
                    line += 1
                if c == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'":
            if i + 2 < n and text[i + 1] == "\\" and i + 3 < n:
                i += 4
                continue
            if i + 2 < n and text[i + 2] == "'":
                i += 3
                continue
        i += 1
    return None


def check_no_rust_comments(errors: list[str]) -> None:
    for path in sorted(CRATES_DIR.rglob("*.rs")):
        text = path.read_text(encoding="utf-8")
        comment_line = find_rust_comment_line(text)
        if comment_line is not None:
            errors.append(f"prose comment found in {path.relative_to(ROOT)}:{comment_line}")


def check_no_python_comments(errors: list[str]) -> None:
    py_dirs = [PYTHON_PKG_DIR, PYTHON_TESTS_DIR, ROOT / "scripts"]
    for base in py_dirs:
        if not base.exists():
            continue
        for ext in ("*.py", "*.pyi"):
            for path in sorted(base.rglob(ext)):
                text = path.read_text(encoding="utf-8")
                reader = io.StringIO(text).readline
                for tok in tokenize.generate_tokens(reader):
                    if tok.type == tokenize.COMMENT:
                        if tok.start == (1, 0) and tok.string.startswith("#!"):
                            continue
                        errors.append(
                            f"prose comment found in {path.relative_to(ROOT)}:{tok.start[0]}"
                        )
                        break
                if path.suffix == ".py":
                    tree = ast.parse(text, filename=str(path))
                    for node in ast.walk(tree):
                        if isinstance(
                            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                        ):
                            if ast.get_docstring(node) is not None:
                                errors.append(
                                    f"prose docstring found in {path.relative_to(ROOT)}"
                                )
                                break


def main() -> int:
    errors: list[str] = []
    check_forbid_unsafe(errors)
    check_clippy_toml(errors)
    check_no_pub_mod(errors)
    check_non_exhaustive_error(errors)
    check_release_strip_none(errors)
    check_faer_isolation(errors)
    check_dependency_purity(errors)
    check_no_rust_comments(errors)
    check_no_python_comments(errors)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("check_source.py: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
