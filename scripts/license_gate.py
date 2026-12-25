"""Audit installed Python package licenses against project policy."""

from __future__ import annotations

import importlib.metadata
import re
from dataclasses import dataclass
from typing import Final

# Behavioral constants (project setup, 2026-12-25)
EXIT_OK            : Final[int] = 0
EXIT_POLICY_FAILED : Final[int] = 1

MISSING_LICENSE_LABEL: Final[str] = "MISSING"

ALLOWED_LICENSE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bmit\b", re.IGNORECASE),
    re.compile(r"\bbsd\b", re.IGNORECASE),
    re.compile(r"\bapache\b", re.IGNORECASE),
    re.compile(r"\bpsf\b", re.IGNORECASE),
    re.compile(r"python software foundation", re.IGNORECASE),
    re.compile(r"\bisc\b", re.IGNORECASE),
    re.compile(r"\bmpl[- ]?2(\.0)?\b", re.IGNORECASE),
    re.compile(r"\bmozilla public license\b", re.IGNORECASE),
    re.compile(r"\blgpl\b", re.IGNORECASE),
    re.compile(r"\blesser general public\b", re.IGNORECASE),
    re.compile(r"\bzlib\b", re.IGNORECASE),
    re.compile(r"\bunlicense\b", re.IGNORECASE),
    re.compile(r"\bcc0\b", re.IGNORECASE),
    re.compile(r"\bcc-by\b", re.IGNORECASE),
    re.compile(r"\bhpnd\b", re.IGNORECASE),
    re.compile(r"\bdinov3 license\b", re.IGNORECASE),
    re.compile(r"\bnvidia\b", re.IGNORECASE),
    re.compile(r"\bcuda\b", re.IGNORECASE),
    re.compile(r"\bpublic domain\b", re.IGNORECASE),
    re.compile(r"\bblue oak\b", re.IGNORECASE),
    re.compile(r"\bboost software\b", re.IGNORECASE),
)

FORBIDDEN_LICENSE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?<!l)(?<!lesser )\bgpl\b", re.IGNORECASE),
    re.compile(r"(?<!l)(?<!lesser )general public license", re.IGNORECASE),
    re.compile(r"\bagpl\b", re.IGNORECASE),
)

# Explicit package-level overrides verified directly against upstream distribution licenses (2026-12-25).
# Leave empty until an installed package requires a verified override.
EXPLICIT_LICENSE_OVERRIDES: Final[dict[str, str]] = {}


@dataclass(frozen=True, slots=True)
class PackageLicenseRecord:
    """Represent one installed distribution and its evaluated license status."""

    name        : str
    version     : str
    license_raw : str
    source      : str
    status      : str
    reason      : str


@dataclass(frozen=True, slots=True)
class LicenseAuditResult:
    """Represent the full license audit summary for an environment."""

    records  : tuple[PackageLicenseRecord, ...]
    failures : tuple[PackageLicenseRecord, ...]


def read_declared_license(dist: importlib.metadata.Distribution) -> tuple[str, str]:
    """Read declared license text and metadata source from one distribution."""
    metadata = dist.metadata
    pkg_name = str(metadata["Name"]).lower() if "Name" in metadata else ""
    if pkg_name in EXPLICIT_LICENSE_OVERRIDES:
        return EXPLICIT_LICENSE_OVERRIDES[pkg_name], "override"

    license_expr = metadata.get("License-Expression")
    if license_expr is not None:
        cleaned_expr = license_expr.strip()
        if cleaned_expr:
            return cleaned_expr, "License-Expression"

    classifiers = metadata.get_all("Classifier")
    if classifiers is not None:
        license_classifiers = [
            entry.split("::", maxsplit=2)[-1].strip() for entry in classifiers if entry.startswith("License ::")
        ]
        if license_classifiers:
            return "; ".join(license_classifiers), "Classifier"

    license_field = metadata.get("License")
    if license_field is not None:
        first_line = license_field.strip().splitlines()[0].strip() if license_field.strip() else ""
        if first_line and first_line.upper() != "UNKNOWN":
            return first_line, "License"

    return MISSING_LICENSE_LABEL, "absent"


def classify_license(license_text: str) -> tuple[str, str]:
    """Classify one declared license string as PASS or FAIL with a reason."""
    cleaned = license_text.strip()
    if not cleaned or cleaned == MISSING_LICENSE_LABEL:
        return "FAIL", "license metadata is absent"

    has_forbidden = any(pattern.search(cleaned) for pattern in FORBIDDEN_LICENSE_PATTERNS)
    if has_forbidden:
        return "FAIL", f"strong copyleft license detected: {cleaned}"

    has_allowed = any(pattern.search(cleaned) for pattern in ALLOWED_LICENSE_PATTERNS)
    if has_allowed:
        return "PASS", "matches allowed license policy"

    return "FAIL", f"unclassified license: {cleaned}"


def audit_distributions(distributions: tuple[importlib.metadata.Distribution, ...]) -> LicenseAuditResult:
    """Audit license metadata for all given distributions."""
    records  : list[PackageLicenseRecord] = []
    failures : list[PackageLicenseRecord] = []

    for dist in distributions:
        metadata      = dist.metadata
        name_value    = metadata.get("Name")
        version_value = metadata.get("Version")
        name          = name_value.strip() if name_value is not None else MISSING_LICENSE_LABEL
        version       = version_value.strip() if version_value is not None else MISSING_LICENSE_LABEL
        license_raw, source = read_declared_license(dist)
        status, reason = classify_license(license_raw)
        record = PackageLicenseRecord(
            name        = name,
            version     = version,
            license_raw = license_raw,
            source      = source,
            status      = status,
            reason      = reason,
        )
        records.append(record)
        if status != "PASS":
            failures.append(record)

    sorted_records  = tuple(sorted(records, key=lambda rec: rec.name.lower()))
    sorted_failures = tuple(sorted(failures, key=lambda rec: rec.name.lower()))
    return LicenseAuditResult(records=sorted_records, failures=sorted_failures)


def main() -> int:
    """Run the dependency license audit on the active Python environment."""
    distributions = tuple(importlib.metadata.distributions())
    result        = audit_distributions(distributions)

    if result.failures:
        print(f"License gate FAILED: {len(result.failures)} of {len(result.records)} packages refused.")
        for item in result.failures:
            print(f"  - {item.name} ({item.version}) [{item.source}]: {item.reason}")
        return EXIT_POLICY_FAILED

    print(f"License gate PASSED: {len(result.records)} packages conform to policy.")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
