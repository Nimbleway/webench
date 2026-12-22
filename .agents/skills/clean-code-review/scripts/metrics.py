"""File length, function length and nesting depth for Python files, with the worst offenders.

Usage: uv run python .agents/skills/clean-code-review/scripts/metrics.py <file or folder>...
"""

import ast
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

NESTING = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Match)
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
LONG_FILE_LINES = 300
LONG_FUNCTION_LINES = 40
DEEP_NESTING = 3
WORST_SHOWN = 8


@dataclass(frozen=True)
class Function:
    location: str
    lines: int
    depth: int


def nesting_depth(node: ast.AST, depth: int = 0) -> int:
    """The deepest stack of ``NESTING`` blocks under ``node``, not counting nested functions and classes."""
    children = [child for child in ast.iter_child_nodes(node) if not isinstance(child, SCOPES)]
    return max((nesting_depth(child, depth + isinstance(child, NESTING)) for child in children), default=depth)


def python_files(paths: list[str]) -> list[Path]:
    return sorted({file for path in map(Path, paths) for file in ([path] if path.is_file() else path.rglob("*.py"))})


def functions(path: Path, tree: ast.Module) -> list[Function]:
    return [
        Function(
            location=f"{path}:{node.lineno} {node.name}",
            lines=(node.end_lineno or node.lineno) - node.lineno + 1,
            depth=nesting_depth(node),
        )
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]


def share(count: int, total: int) -> str:
    return f"{count} ({100 * count / total:.0f}%)"


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    sources = {path: path.read_text() for path in python_files(paths)}
    found = [function for path, source in sources.items() for function in functions(path, ast.parse(source))]
    if not found:
        print("no Python functions in the given paths", file=sys.stderr)
        return 1
    file_lines = {path: len(source.splitlines()) for path, source in sources.items()}
    long_functions = sum(function.lines > LONG_FUNCTION_LINES for function in found)
    deep_functions = sum(function.depth >= DEEP_NESTING for function in found)
    print(f"{len(file_lines)} files, {len(found)} functions")
    print(
        f"file lines: median {statistics.median(file_lines.values()):.0f}, max {max(file_lines.values())}, "
        f"over {LONG_FILE_LINES}: {sum(lines > LONG_FILE_LINES for lines in file_lines.values())}"
    )
    print(
        f"function lines: median {statistics.median(function.lines for function in found):.0f}, "
        f"over {LONG_FUNCTION_LINES}: {share(long_functions, len(found))}"
    )
    print(f"nesting {DEEP_NESTING} or deeper: {share(deep_functions, len(found))}")
    print("largest files:")
    for path, lines in sorted(file_lines.items(), key=lambda item: item[1])[-WORST_SHOWN:]:
        print(f"  {lines:5d}  {path}")
    print("longest functions:")
    for function in sorted(found, key=lambda function: function.lines)[-WORST_SHOWN:]:
        print(f"  {function.lines:5d} lines, depth {function.depth}  {function.location}")
    print("deepest functions:")
    for function in sorted(found, key=lambda function: (function.depth, function.lines))[-WORST_SHOWN:]:
        print(f"  depth {function.depth}, {function.lines:5d} lines  {function.location}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
