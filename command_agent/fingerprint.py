"""Code fingerprint for experiment provenance.

A run is only comparable to another run if the code that produced it was the
same. Every experiment result carries the fingerprint of the files that actually
shape a mission: the Python planners, the AFSIM controller, the generated
observation instrumentation, the wrappers and the scenario configs.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

# Files and globs that change what a mission does. Docs and tests are excluded on
# purpose: editing a test must not change the fingerprint of an experiment.
#
# The rule itself is versioned. Widening the coverage does **not** invalidate
# earlier results: each result keeps the fingerprint it was produced under, and
# reports name the version next to the value.
V1_PATTERNS = (
    "command_agent/*.py",
    "scenario/agent_task_controller.txt",
    "scenario/user27_observation.txt",
    "scenario/user27_task_bridge*.txt",
    "configs/user27/platform-control.json",
    "configs/capabilities/user27_iads.json",
)
V2_PATTERNS = V1_PATTERNS + (
    # The second scenario's observation instrumentation decides how the M1
    # device state reaches an archive, so it belongs in the fingerprint too.
    "scenario/spiderweb_m1/sw_observation.txt",
)
FINGERPRINT_PATTERNS_BY_VERSION = {
    "v1": V1_PATTERNS,
    "v2": V2_PATTERNS,
}
FINGERPRINT_VERSION = "v2"
# Kept for callers that predate versioning; it is the current rule.
FINGERPRINT_PATTERNS = FINGERPRINT_PATTERNS_BY_VERSION[FINGERPRINT_VERSION]


def fingerprint_version() -> str:
    """The rule version a *new* run should record."""
    return FINGERPRINT_VERSION


def _digest(paths: list[Path]) -> str:
    hasher = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        hasher.update(relative.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()[:12]


def fingerprint_paths(
    root: Path = ROOT, version: str = FINGERPRINT_VERSION,
) -> list[Path]:
    try:
        patterns = FINGERPRINT_PATTERNS_BY_VERSION[version]
    except KeyError as exc:
        raise ValueError(f"UNKNOWN_FINGERPRINT_VERSION:{version}") from exc
    paths: set[Path] = set()
    for pattern in patterns:
        paths.update(root.glob(pattern))
    return sorted(path for path in paths if path.is_file())


@lru_cache(maxsize=8)
def code_fingerprint(
    root: str = str(ROOT), version: str = FINGERPRINT_VERSION,
) -> str:
    """Stable short hash of the mission-shaping files under one rule version."""
    return _digest(fingerprint_paths(Path(root), version))


def fingerprint_record(root: str = str(ROOT)) -> dict:
    """Everything a new run has to record about the code that produced it."""
    return {
        "fingerprint_version": fingerprint_version(),
        "code_fingerprint": code_fingerprint(root),
        "code_revision": repo_revision(root),
    }


@lru_cache(maxsize=8)
def fingerprint_files(
    root: str = str(ROOT), version: str = FINGERPRINT_VERSION,
) -> tuple[tuple[str, str], ...]:
    """Per-file hashes, for the audit trail stored next to the results."""
    return tuple(
        (
            path.relative_to(Path(root)).as_posix(),
            hashlib.sha256(path.read_bytes()).hexdigest()[:12],
        )
        for path in fingerprint_paths(Path(root), version)
    )


@lru_cache(maxsize=4)
def repo_revision(root: str = str(ROOT)) -> str:
    """Short git revision of the checkout, or a marker when it is not a repo.

    The fingerprint answers "was this the same code"; the revision answers "which
    commit was it". A paper table needs both, and a working tree with uncommitted
    changes has to say so rather than pretend to be a clean revision.
    """
    import subprocess

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

    revision = _git("rev-parse", "--short", "HEAD")
    if not revision:
        return "no-git"
    dirty = bool(_git("status", "--porcelain"))
    return f"{revision}+dirty" if dirty else revision


def result_revisions(rows) -> list[str]:
    """Distinct git revisions recorded by the runs themselves."""
    return sorted({
        str(row["code_revision"]) for row in rows if row.get("code_revision")
    })


def revision_line(rows) -> str:
    """Markdown line naming the revision that produced *rows*.

    Reports used to stamp the revision of the moment the report was written, so a
    later docs-only commit relabelled results that an older build had produced.
    Each result now carries ``code_revision``; the current checkout is only a
    fallback for results written before that field existed.
    """
    revisions = result_revisions(rows)
    if not revisions:
        return (f"代码版本：**未记录**（结果未保存运行版本；"
                f"本文件生成于 `{repo_revision()}`）\n")
    suffix = "（一致）" if len(revisions) == 1 else "（**不一致，结果不可横向比较**）"
    return f"代码版本：`{', '.join(revisions)}`（运行记录）{suffix}\n"
