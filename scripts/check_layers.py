#!/usr/bin/env python3
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = ROOT / "crates" / "lieflow-core" / "src"

LAYER_RANK: dict[str, int] = {
    "error": 0,
    "lie": 1,
    "linalg": 2,
    "basis": 2,
    "spline": 3,
    "diff": 4,
}

CRATE_REF_RE = re.compile(r"\bcrate::([a-zA-Z_][a-zA-Z0-9_]*)")


def module_of_path(path: Path) -> str | None:
    rel = path.relative_to(CORE_SRC)
    if rel.name == "lib.rs" and len(rel.parts) == 1:
        return None
    if len(rel.parts) == 1:
        return rel.stem
    return rel.parts[0]


def main() -> int:
    errors: list[str] = []
    for path in sorted(CORE_SRC.rglob("*.rs")):
        src_mod = module_of_path(path)
        if src_mod is None:
            continue
        if src_mod not in LAYER_RANK:
            errors.append(
                f"Unranked top-level module '{src_mod}' in {path.relative_to(ROOT)}"
            )
            continue
        src_rank = LAYER_RANK[src_mod]
        text = path.read_text(encoding="utf-8")
        for match in CRATE_REF_RE.finditer(text):
            target = match.group(1)
            if target not in LAYER_RANK:
                continue
            target_rank = LAYER_RANK[target]
            if target != src_mod and target_rank >= src_rank:
                errors.append(
                    f"Layer violation in {path.relative_to(ROOT)}: "
                    f"{src_mod} (rank {src_rank}) depends on {target} (rank {target_rank})"
                )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("check_layers.py: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
