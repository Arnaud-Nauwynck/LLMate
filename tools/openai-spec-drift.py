#!/usr/bin/env python3
"""Spec drift checker: request fields of the OpenAI API that LLMate's /v1 controllers never read.

For each request schema of the OpenAI OpenAPI specs (under _arnaud/OpenAI-apis/apis/*/openapi.json),
this lists the properties (following allOf / anyOf / oneOf and $ref) and greps the Java sources of
the openai/ package (src/main/java/com/llmate/openai) for each property name as a quoted literal.
Properties with no match are printed as gaps, so a spec update shows new fields.

Matching is textual: a field counts as handled when the quoted name appears anywhere in the package.
That is a heuristic; it does not prove the field is behaviourally honoured.

It also checks the enum values of those request properties (same textual match, informational only:
they do not count toward --strict), and lists the operations (METHOD path) of all specs.

With --baseline DIR (an older copy of the spec root, same layout), it prints what a spec refresh
added or removed: request properties per schema, and operations across all specs.

Exits 0 always (informational report). Use --strict to exit 1 when any gap is found.

Usage:
    python3 -I tools/openai-spec-drift.py [--strict] [--spec-root DIR] [--source-dir DIR] [--baseline DIR]
"""
import argparse
import glob
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Request schemas checked, with the spec directory that defines them.
REQUEST_SCHEMAS = [
    ("responses", "CreateResponse"),
    ("chat", "CreateChatCompletionRequest"),
    ("images", "CreateImageRequest"),
    ("audio", "CreateSpeechRequest"),
    ("audio", "CreateTranscriptionRequest"),
    ("embeddings", "CreateEmbeddingRequest"),
    ("moderations", "CreateModerationRequest"),
]

COMBINATORS = ("allOf", "anyOf", "oneOf")
REF_PREFIX = "#/components/schemas/"


def load_schemas(spec_path):
    with open(spec_path, encoding="utf-8") as f:
        return json.load(f).get("components", {}).get("schemas", {})


def collect_properties(schemas, name, seen=None):
    """Return the set of property names of schema `name`, resolving refs and combinators."""
    if seen is None:
        seen = set()
    if name in seen or name not in schemas:
        return set()
    seen.add(name)
    return _collect(schemas, schemas[name], seen)


def _collect(schemas, node, seen):
    props = set()
    if not isinstance(node, dict):
        return props
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith(REF_PREFIX):
        props |= collect_properties(schemas, ref[len(REF_PREFIX):], seen)
    for key, value in node.get("properties", {}).items():
        props.add(key)
    for comb in COMBINATORS:
        for sub in node.get(comb, []) or []:
            props |= _collect(schemas, sub, seen)
    return props


def collect_enum_values(schemas, node, seen=None):
    """Return the string enum values reachable from `node` (following $ref, combinators and properties)."""
    if seen is None:
        seen = set()
    out = set()
    if not isinstance(node, dict):
        return out
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith(REF_PREFIX):
        name = ref[len(REF_PREFIX):]
        if name not in seen and name in schemas:
            seen.add(name)
            out |= collect_enum_values(schemas, schemas[name], seen)
    out |= {v for v in (node.get("enum") or []) if isinstance(v, str)}
    for value in (node.get("properties") or {}).values():
        out |= collect_enum_values(schemas, value, seen)
    for comb in COMBINATORS:
        for sub in node.get(comb, []) or []:
            out |= collect_enum_values(schemas, sub, seen)
    return out


HTTP_METHODS = ("get", "post", "put", "patch", "delete")


def load_operations(spec_root):
    """Return the set of 'METHOD /path' over every openapi.json under spec_root."""
    ops = set()
    for spec_path in glob.glob(os.path.join(spec_root, "*", "openapi.json")):
        with open(spec_path, encoding="utf-8") as f:
            paths = json.load(f).get("paths", {})
        for path, item in paths.items():
            for method in item:
                if method in HTTP_METHODS:
                    ops.add(f"{method.upper()} {path}")
    return ops


def read_sources(source_dir):
    """Concatenate every .java file under source_dir, keyed by path."""
    texts = {}
    for dirpath, _dirnames, filenames in os.walk(source_dir):
        for name in filenames:
            if name.endswith(".java"):
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as f:
                    texts[path] = f.read()
    return texts


def is_handled(prop, sources):
    literal = re.compile(r'"' + re.escape(prop) + r'"')
    return any(literal.search(text) for text in sources.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--strict", action="store_true", help="exit 1 when any gap is found")
    parser.add_argument("--spec-root", default=os.path.join(REPO_ROOT, "_arnaud", "OpenAI-apis", "apis"))
    parser.add_argument("--source-dir", default=os.path.join(REPO_ROOT, "src", "main", "java", "com", "llmate", "openai"))
    parser.add_argument("--baseline", help="older spec root to diff against (reports added/removed)")
    args = parser.parse_args(argv)

    sources = read_sources(args.source_dir)
    if not sources:
        print(f"no Java sources found under {args.source_dir}", file=sys.stderr)
        return 2

    total_gaps = 0
    for spec_dir, schema_name in REQUEST_SCHEMAS:
        spec_path = os.path.join(args.spec_root, spec_dir, "openapi.json")
        if not os.path.isfile(spec_path):
            print(f"[{schema_name}] missing spec file {spec_path}", file=sys.stderr)
            total_gaps += 1
            continue
        schemas = load_schemas(spec_path)
        if schema_name not in schemas:
            print(f"[{schema_name}] not found in {spec_path}", file=sys.stderr)
            total_gaps += 1
            continue
        props = sorted(collect_properties(schemas, schema_name))
        gaps = [p for p in props if not is_handled(p, sources)]
        total_gaps += len(gaps)
        print(f"[{schema_name}] {len(props)} properties, {len(gaps)} not read by the openai/ package")
        for p in gaps:
            print(f"  - {p}")

        enums = sorted(collect_enum_values(schemas, schemas[schema_name]))
        # Informational only: most enum values are model ids or data, not code strings, so they do not count toward --strict.
        enum_gaps = [v for v in enums if not is_handled(v, sources)]
        print(f"[{schema_name}] {len(enums)} enum values, {len(enum_gaps)} not found in the openai/ package (not counted)")
        for v in enum_gaps:
            print(f"  - enum {v}")

    if args.baseline:
        print_refresh_diff(args.baseline, args.spec_root)

    print(f"\ntotal gaps: {total_gaps}")
    return 1 if (args.strict and total_gaps) else 0


def print_refresh_diff(baseline_root, current_root):
    """Print request properties and operations added or removed between two spec roots."""
    print("\n== spec refresh: request properties (baseline -> current) ==")
    changed = False
    for spec_dir, schema_name in REQUEST_SCHEMAS:
        old_path = os.path.join(baseline_root, spec_dir, "openapi.json")
        new_path = os.path.join(current_root, spec_dir, "openapi.json")
        if not (os.path.isfile(old_path) and os.path.isfile(new_path)):
            continue
        old = collect_properties(load_schemas(old_path), schema_name)
        new = collect_properties(load_schemas(new_path), schema_name)
        for p in sorted(new - old):
            print(f"  + {schema_name}.{p}")
            changed = True
        for p in sorted(old - new):
            print(f"  - {schema_name}.{p}")
            changed = True
    if not changed:
        print("  (none)")

    print("== spec refresh: operations (baseline -> current) ==")
    old_ops = load_operations(baseline_root)
    new_ops = load_operations(current_root)
    for op in sorted(new_ops - old_ops):
        print(f"  + {op}")
    for op in sorted(old_ops - new_ops):
        print(f"  - {op}")
    if old_ops == new_ops:
        print("  (none)")


if __name__ == "__main__":
    sys.exit(main())
