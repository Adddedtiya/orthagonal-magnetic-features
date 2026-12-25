"""Run ruff format and apply AST-safe vertical column alignment to Python files."""

from __future__ import annotations

import argparse
import ast
import io
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Final

# Behavioral constants (project default, 2026-12-20)
MAX_ALIGN_NAME_LENGTH : Final[int] = 40
MIN_GROUP_SIZE        : Final[int] = 2
EXIT_OK               : Final[int] = 0
EXIT_NEEDS_FORMAT     : Final[int] = 1
EXIT_ERROR            : Final[int] = 2
IGNORED_DIR_NAMES: Final[frozenset[str]] = frozenset(
    {".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv", "__pycache__", "build", "dist"}
)
STATEMENT_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "async",
        "assert",
        "break",
        "case",
        "class",
        "continue",
        "def",
        "del",
        "elif",
        "else",
        "except",
        "finally",
        "for",
        "from",
        "if",
        "import",
        "lambda",
        "match",
        "pass",
        "raise",
        "return",
        "try",
        "while",
        "with",
        "yield",
    }
)


@dataclass(frozen=True, slots=True)
class AlignedLine:
    """Describe one single-line declaration eligible for vertical alignment."""

    line_index : int
    indent     : str
    kind       : str
    lhs        : str
    type_part  : str
    rhs        : str


def collect_python_files(targets: tuple[Path, ...]) -> tuple[Path, ...]:
    """Collect sorted Python source files from file and directory targets."""
    found: list[Path] = []
    for target in targets:
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {target}")
        if target.is_file():
            if target.suffix == ".py":
                found.append(target)
            continue
        for candidate in sorted(target.rglob("*.py")):
            if any(part in IGNORED_DIR_NAMES for part in candidate.parts):
                continue
            found.append(candidate)
    return tuple(dict.fromkeys(found))


def run_ruff_format(source: str, file_path: Path) -> str:
    """Format Python source text in memory with ruff format.

    Raises:
        RuntimeError: Ruff format returns a non-zero exit code.
    """
    result = subprocess.run(
        ["ruff", "format", "--stdin-filename", str(file_path), "-"],
        input          = source,
        text           = True,
        capture_output = True,
        check          = False,
    )
    if result.returncode != EXIT_OK:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"ruff format failed for {file_path}: {detail}")
    return result.stdout


def extract_alignable_lines(source: str) -> dict[int, AlignedLine]:
    """Parse token streams to find single-line declarations eligible for alignment."""
    raw_lines = source.splitlines(keepends=False)
    by_line         : dict[int, list[tokenize.TokenInfo]] = {}
    multiline_lines : set[int]                            = set()

    reader = io.StringIO(source).readline
    for tok in tokenize.generate_tokens(reader):
        if tok.type in (
            tokenize.ENCODING,
            tokenize.ENDMARKER,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
        ):
            continue
        start_row = tok.start[0]
        end_row   = tok.end[0]
        if start_row != end_row:
            for row in range(start_row, end_row + 1):
                multiline_lines.add(row)
            continue
        by_line.setdefault(start_row, []).append(tok)

    candidates: dict[int, AlignedLine] = {}
    for row, tokens in by_line.items():
        if row in multiline_lines:
            continue
        code_tokens = [tok for tok in tokens if tok.type != tokenize.COMMENT]
        if not code_tokens:
            continue

        parsed = parse_single_line_declaration(row - 1, raw_lines[row - 1], code_tokens)
        if parsed is not None:
            candidates[row - 1] = parsed

    return candidates


def parse_single_line_declaration(
    line_index  : int,
    raw_line    : str,
    code_tokens : list[tokenize.TokenInfo],
) -> AlignedLine | None:
    """Parse one single-line declaration or return None if it is ineligible."""
    first = code_tokens[0]
    if first.type != tokenize.NAME or first.string in STATEMENT_KEYWORDS:
        return None

    # Walk tokens at bracket depth 0 to locate the top-level ':' and '='.
    depth = 0
    colon_tok : tokenize.TokenInfo | None = None
    equal_tok : tokenize.TokenInfo | None = None
    for tok in code_tokens:
        if tok.type == tokenize.OP:
            if tok.string in "([{":
                depth += 1
                continue
            if tok.string in ")]}":
                depth -= 1
                if depth < 0:
                    return None
                continue
            if depth == 0:
                if tok.string == ":" and colon_tok is None and equal_tok is None:
                    colon_tok = tok
                elif tok.string == "=" and equal_tok is None:
                    equal_tok = tok
                elif tok.string == ";":
                    return None

    if depth != 0:
        return None

    # Leading indentation must use spaces only.
    indent_len = len(raw_line) - len(raw_line.lstrip(" "))
    indent     = raw_line[:indent_len]
    if "\t" in raw_line[: first.start[1]]:
        return None

    if colon_tok is not None and equal_tok is not None:
        lhs       = raw_line[indent_len : colon_tok.start[1]].strip()
        type_part = raw_line[colon_tok.end[1] : equal_tok.start[1]].strip()
        rhs       = raw_line[equal_tok.end[1] :].strip()
        kind      = "annot_assign"
    elif colon_tok is not None:
        lhs       = raw_line[indent_len : colon_tok.start[1]].strip()
        type_part = raw_line[colon_tok.end[1] :].strip()
        rhs       = ""
        kind      = "annot_only"
    elif equal_tok is not None:
        lhs       = raw_line[indent_len : equal_tok.start[1]].strip()
        type_part = ""
        rhs       = raw_line[equal_tok.end[1] :].strip()
        kind      = "assign_only"
    else:
        return None

    if not lhs or len(lhs) > MAX_ALIGN_NAME_LENGTH:
        return None
    # Restrict LHS to simple identifiers or dotted attribute targets (such as self.x).
    if not all(part.isidentifier() for part in lhs.split(".")):
        return None

    return AlignedLine(
        line_index = line_index,
        indent     = indent,
        kind       = kind,
        lhs        = lhs,
        type_part  = type_part,
        rhs        = rhs,
    )


def format_group(group: list[AlignedLine]) -> dict[int, str]:
    """Align one contiguous group of compatible declarations."""
    if len(group) < MIN_GROUP_SIZE:
        return {}

    max_lhs  = max(len(item.lhs) for item in group)
    has_type = any(item.kind in ("annot_only", "annot_assign") for item in group)
    max_type = max((len(item.type_part) for item in group if item.kind == "annot_assign"), default=0)

    rebuilt: dict[int, str] = {}
    for item in group:
        lhs_pad = " " * (max_lhs - len(item.lhs))
        if item.kind == "annot_only":
            rebuilt[item.line_index] = f"{item.indent}{item.lhs}{lhs_pad} : {item.type_part}"
        elif item.kind == "annot_assign":
            type_pad = " " * (max_type - len(item.type_part))
            rebuilt[item.line_index] = f"{item.indent}{item.lhs}{lhs_pad} : {item.type_part}{type_pad} = {item.rhs}"
        elif not has_type:
            rebuilt[item.line_index] = f"{item.indent}{item.lhs}{lhs_pad} = {item.rhs}"
    return rebuilt


def align_columns(source: str) -> str:
    """Apply vertical column alignment to consecutive declaration groups."""
    lines      = source.splitlines(keepends=False)
    candidates = extract_alignable_lines(source)
    if not candidates:
        return source

    replacements  : dict[int, str]    = {}
    current_group : list[AlignedLine] = []

    def flush_group() -> None:
        if current_group:
            replacements.update(format_group(current_group))
            current_group.clear()

    for idx in range(len(lines)):
        item = candidates.get(idx)
        if item is None:
            flush_group()
            continue

        if not current_group:
            current_group.append(item)
            continue

        prev            = current_group[-1]
        same_indent     = prev.indent == item.indent
        compatible_kind = prev.kind == item.kind or {prev.kind, item.kind} == {"annot_only", "annot_assign"}
        if same_indent and compatible_kind:
            current_group.append(item)
        else:
            flush_group()
            current_group.append(item)

    flush_group()

    if not replacements:
        return source

    output_lines = [replacements.get(idx, line) for idx, line in enumerate(lines)]
    ending       = "\n" if source.endswith("\n") else ""
    return "\n".join(output_lines) + ending


def assert_ast_equivalent(before: str, after: str, file_path: Path) -> None:
    """Test that formatting preserves the exact Python AST.

    Raises:
        RuntimeError: The parsed AST differs before and after alignment.
    """
    before_dump = ast.dump(ast.parse(before, filename=str(file_path)), include_attributes=False)
    after_dump  = ast.dump(ast.parse(after, filename=str(file_path)), include_attributes=False)
    if before_dump != after_dump:
        raise RuntimeError(f"AST changed after alignment for {file_path}; refusing to write.")


def format_source(source: str, file_path: Path) -> str:
    """Run ruff format followed by AST-safe vertical column alignment."""
    ruff_formatted = run_ruff_format(source, file_path)
    aligned        = align_columns(ruff_formatted)
    assert_ast_equivalent(ruff_formatted, aligned, file_path)
    return aligned


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Format Python files with ruff format and vertical column alignment.")
    parser.add_argument(
        "--check",
        action = "store_true",
        help   = "Exit with code 1 if any file requires formatting changes.",
    )
    parser.add_argument(
        "paths",
        nargs = "+",
        type  = Path,
        help  = "Files or directories to format.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Format Python files or report files that require formatting."""
    args = parse_args(argv)
    try:
        py_files = collect_python_files(tuple(args.paths))
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERROR

    changed_files: list[Path] = []
    for file_path in py_files:
        original = file_path.read_text(encoding="utf-8")
        try:
            formatted = format_source(original, file_path)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_ERROR

        if formatted != original:
            changed_files.append(file_path)
            if not args.check:
                file_path.write_text(formatted, encoding="utf-8")

    if args.check:
        if changed_files:
            for file_path in changed_files:
                print(f"Requires formatting: {file_path}")
            return EXIT_NEEDS_FORMAT
        print(f"All {len(py_files)} Python files are formatted.")
        return EXIT_OK

    print(f"Formatted {len(changed_files)} of {len(py_files)} Python files.")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
