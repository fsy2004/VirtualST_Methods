"""Pin an explicit local source dependency union without importing research code.

This is source/runtime metadata, never an execution or scientific certificate.
Dynamic imports must be supplied as additional --entry paths by the release owner.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


def source_union(root: Path, entries: list[str]) -> dict:
    src = root / "src"
    pending = [root / item for item in entries]
    seen, external, dynamic = {}, set(), []

    def local_module(name: str):
        path = src.joinpath(*name.split("."))
        for candidate in (path.with_suffix(".py"), path / "__init__.py"):
            if candidate.is_file():
                return candidate
        return None

    while pending:
        path = pending.pop().resolve(strict=True)
        relative = path.relative_to(root).as_posix()
        if relative in seen:
            continue
        raw = path.read_bytes()
        tree = ast.parse(raw, filename=relative)
        seen[relative] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        package = None
        if path.is_relative_to(src):
            parts = path.relative_to(src).with_suffix("").parts
            package = list(parts[:-1])
            for n in range(1, len(package) + 1):
                init = src.joinpath(*package[:n], "__init__.py")
                if init.is_file():
                    pending.append(init)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    if package is None or node.level > len(package):
                        raise ValueError(f"Unresolved relative import: {relative}:{node.lineno}")
                    base = package[:len(package) - node.level + 1]
                    if node.module:
                        base += node.module.split(".")
                    prefix = ".".join(base)
                else:
                    prefix = node.module or ""
                names = [prefix] + [prefix + "." + alias.name for alias in node.names if alias.name != "*"]
            elif isinstance(node, ast.Call):
                target = node.func
                if (isinstance(target, ast.Name) and target.id == "__import__") or (
                    isinstance(target, ast.Attribute) and target.attr == "import_module"
                ):
                    dynamic.append({"path": relative, "line": node.lineno, "expression": ast.unparse(node)})
            for name in names:
                local = local_module(name)
                if local is not None:
                    pending.append(local)
                elif name == "virtualst" or name.startswith("virtualst."):
                    # from module import symbol is covered by the module itself.
                    if not any(local_module(".".join(name.split(".")[:n])) for n in range(1, len(name.split(".")))):
                        raise ValueError(f"Missing local dependency {name} in {relative}")
                elif name:
                    external.add(name.split(".")[0])
    return {"sources": dict(sorted(seen.items())), "external_import_roots": sorted(external),
            "dynamic_imports_require_explicit_review": dynamic}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--entry", action="append", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = args.output.resolve()
    output.relative_to(root)
    union = source_union(root, args.entry)
    distributions = {}
    for name in ("torch", "numpy", "safetensors", "timm"):
        try:
            distributions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            distributions[name] = None
    union.update(schema="virtualst.source_union.v1", entries=args.entry,
                 git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                 runtime={"executable": sys.executable, "version": sys.version,
                          "platform": platform.platform(), "distribution_metadata_only": distributions},
                 scientific_execution=False,
                 limitation="Static Python imports plus explicit entries; dynamic/file-driven plugins and binary dependencies require release-owner review.")
    encoded = (json.dumps(union, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    # Exclusive creation preserves every released pinset.
    with output.open("xb") as stream:
        stream.write(encoded)
    print(json.dumps({"sources": len(union["sources"]), "output": str(output),
                      "sha256": hashlib.sha256(encoded).hexdigest(), "scientific_execution": False}))


if __name__ == "__main__":
    main()
