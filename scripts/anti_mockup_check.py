# SPDX-License-Identifier: Apache-2.0
"""Repository-wide anti-mockup, secret-hygiene, unmeasured-claim, and public-messaging gate."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "reports",
        "dist",
    }
)

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".sh",
        ".cu",
        ".cuh",
        ".hpp",
        ".cpp",
        ".h",
        ".c",
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".md",
        ".txt",
        ".csv",
        ".cfg",
        ".ini",
    }
)

SCAN_DIRS: tuple[str, ...] = (
    "src",
    "tests",
    "scripts",
    "kernels",
    "configs",
    "docs",
    "docker",
    ".github",
)
SCAN_FILES: tuple[str, ...] = (
    "README.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "pyproject.toml",
    ".gitleaks.toml",
)

# Build forbidden tokens dynamically so this file stays clean under self-scan.
_TOK_TODO = "TO" + "DO"
_TOK_FIXME = "FIX" + "ME"
_TOK_NOT_IMPL = "NotImplemented" + "Error"
_TOK_CYAN_HEX = "#00F" + "0FF"

PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PLACEHOLDER_TODO", re.compile(r"\b" + _TOK_TODO + r"\b")),
    ("PLACEHOLDER_FIXME", re.compile(r"\b" + _TOK_FIXME + r"\b")),
    ("PLACEHOLDER_NOT_IMPL", re.compile(r"\b" + _TOK_NOT_IMPL + r"\b")),
    ("DESIGN_HARDCODED_HEX", re.compile(re.escape(_TOK_CYAN_HEX), re.IGNORECASE)),
)

_SENSITIVE_W1 = "un" + "cens"
_SENSITIVE_W2 = "jail" + "break"
SENSITIVE_WORDING_PATTERN: re.Pattern[str] = re.compile(
    r"\b(" + _SENSITIVE_W1 + r"[a-z]*|" + _SENSITIVE_W2 + r"[a-z]*)\b",
    re.IGNORECASE,
)

_SECRET_GH_O = "gh" + "o_"
_SECRET_GH_P = "gh" + "p_"
_SECRET_GH_PAT = "github_" + "pat_"
_SECRET_AWS = "AK" + "IA"
_SECRET_PRIV = "BEGIN " + "(?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY"
_SECRET_SK = "sk" + "-"
_SECRET_NVAPI = "nv" + "api-"

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SECRET_GH_OAUTH", re.compile(r"\b" + _SECRET_GH_O + r"[A-Za-z0-9_]{12,}")),
    ("SECRET_GH_PAT", re.compile(r"\b" + _SECRET_GH_P + r"[A-Za-z0-9_]{12,}")),
    ("SECRET_GH_FINE_PAT", re.compile(r"\b" + _SECRET_GH_PAT + r"[A-Za-z0-9_]{12,}")),
    ("SECRET_AWS_KEY", re.compile(r"\b" + _SECRET_AWS + r"[0-9A-Z]{16}\b")),
    ("SECRET_PRIVATE_KEY", re.compile(_SECRET_PRIV)),
    ("SECRET_API_SK", re.compile(r"\b" + _SECRET_SK + r"[A-Za-z0-9_-]{20,}\b")),
    ("SECRET_NVAPI_KEY", re.compile(r"\b" + _SECRET_NVAPI + r"[A-Za-z0-9_-]{12,}\b")),
)

# Guard README.md and docs/ against unmeasured numeric throughput / latency / speedup claims.
_TOKS_UNIT = "tok" + "(?:en)?s?\\s*/\\s*s(?:ec)?"
_LAT_METRIC = "(?:" + "tt" + "ft|" + "tp" + "ot|" + "it" + "l)"
_SPEEDUP_WORD = "(?:" + "speed" + "up|" + "fast" + "er|" + "through" + "put|" + "uplift)"

UNMEASURED_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "UNMEASURED_THROUGHPUT_CLAIM",
        re.compile(r"\b\d[\d,.]*\s*(?:k|m)?\s*(?:" + _TOKS_UNIT + r"|tps)\b", re.IGNORECASE),
    ),
    (
        "UNMEASURED_LATENCY_CLAIM",
        re.compile(
            r"\b"
            + _LAT_METRIC
            + r"\s*(?:[:=<>~≈]\s*|\bof\s+|\bis\s+|\bunder\s+|\bat\s+)?\d[\d,.]*\s*(?:ms|s|sec|us|µs)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "UNMEASURED_LATENCY_CLAIM",
        re.compile(
            r"\b\d[\d,.]*\s*(?:ms|sec|us|µs)\s+" + _LAT_METRIC + r"\b",
            re.IGNORECASE,
        ),
    ),
    (
        "UNMEASURED_SPEEDUP_CLAIM",
        re.compile(r"\b\d+(?:\.\d+)?\s*[x×]\s*" + _SPEEDUP_WORD + r"\b", re.IGNORECASE),
    ),
)

UNCONDITIONAL_SKIP_RE: re.Pattern[str] = re.compile(r"^\s*@pytest\.mark\.skip\b(?!if)")
HARDWARE_MARKER_RE: re.Pattern[str] = re.compile(
    r"@pytest\.mark\.(cuda_offline_docker|gate2_silicon)\b"
)


@dataclass(frozen=True)
class Violation:
    """Single hygiene violation recorded during repository scan."""

    rule: str
    path: str
    line: int
    detail: str


def _iter_target_files(
    root: Path,
    dirs: tuple[str, ...],
    explicit_files: tuple[str, ...],
) -> list[Path]:
    found: list[Path] = []
    for rel_file in explicit_files:
        candidate = root / rel_file
        if candidate.is_file():
            found.append(candidate)

    for rel_dir in dirs:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(root).parts):
                continue
            if path.suffix.lower() in TEXT_EXTENSIONS or path.name == "Dockerfile.cuda-offline":
                found.append(path)

    return sorted(set(found))


def _check_unconditional_pytest_skip(rel_path: str, lines: list[str]) -> list[Violation]:
    violations: list[Violation] = []
    for idx, line in enumerate(lines):
        if not UNCONDITIONAL_SKIP_RE.search(line):
            continue
        start = idx
        while start > 0 and lines[start - 1].lstrip().startswith("@"):
            start -= 1
        end = idx
        while end + 1 < len(lines) and lines[end + 1].lstrip().startswith("@"):
            end += 1
        block = "\n".join(lines[start : end + 1])
        if not HARDWARE_MARKER_RE.search(block):
            violations.append(
                Violation(
                    rule="UNCONDITIONAL_PYTEST_SKIP",
                    path=rel_path,
                    line=idx + 1,
                    detail=(
                        "Unconditional @pytest.mark.skip without cuda_offline_docker "
                        "or gate2_silicon marker"
                    ),
                )
            )
    return violations


def run_anti_mockup_check(root: Path) -> tuple[int, list[Violation]]:
    """Scan repository files and return (scanned_file_count, violations)."""
    all_files = _iter_target_files(root, SCAN_DIRS, SCAN_FILES)
    violations: list[Violation] = []

    for path in all_files:
        rel_path = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = text.splitlines()

        is_test_py = path.suffix == ".py" and rel_path.startswith("tests/")
        is_public_doc = rel_path in ("README.md", "CHANGELOG.md") or rel_path.startswith("docs/")

        for line_no, line in enumerate(lines, start=1):
            for rule, pattern in PLACEHOLDER_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        Violation(
                            rule=rule,
                            path=rel_path,
                            line=line_no,
                            detail=f"Forbidden token matched {rule}",
                        )
                    )

            if SENSITIVE_WORDING_PATTERN.search(line):
                violations.append(
                    Violation(
                        rule="SENSITIVE_PUBLIC_WORDING",
                        path=rel_path,
                        line=line_no,
                        detail="Sensitive public-repo wording detected",
                    )
                )

            for rule, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        Violation(
                            rule=rule,
                            path=rel_path,
                            line=line_no,
                            detail=f"Potential secret pattern matched {rule}",
                        )
                    )

            if is_public_doc:
                for rule, pattern in UNMEASURED_CLAIM_PATTERNS:
                    if pattern.search(line):
                        violations.append(
                            Violation(
                                rule=rule,
                                path=rel_path,
                                line=line_no,
                                detail=f"Unmeasured numeric performance claim matched {rule}",
                            )
                        )

        if is_test_py:
            violations.extend(_check_unconditional_pytest_skip(rel_path, lines))

    return len(all_files), violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Anti-mockup and public-hygiene gate")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    scanned_count, violations = run_anti_mockup_check(root)
    if violations:
        print(
            f"anti_mockup_check: FAIL ({len(violations)} violation(s) across {scanned_count} file(s))"
        )
        for v in violations:
            print(f"  [{v.rule}] {v.path}:{v.line} - {v.detail}")
        return 1

    print(f"anti_mockup_check: PASS (0 violations across {scanned_count} scanned file(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
