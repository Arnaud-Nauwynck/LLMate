#!/usr/bin/env python3
"""Spec drift checker: request fields of the OpenAI API that LLMate's /v1 controllers never read.

For each request schema of the OpenAI OpenAPI specs (under _arnaud/OpenAI-apis/apis/*/openapi.json),
this lists the properties (following allOf / anyOf / oneOf and $ref) and greps the Java sources of
the openai/ package (src/main/java/com/llmate/openai) for each property name as a quoted literal.
Properties with no match are printed as gaps, so a spec update shows new fields.

Matching is textual: a field counts as handled when the quoted name appears anywhere in the package.
That is a heuristic; it does not prove the field is behaviourally honoured.

Exits 0 always (informational report). Use --strict to exit 1 when any gap is found.

Usage:
    python3 -I tools/openai-spec-drift.py [--strict] [--spec-root DIR] [--source-dir DIR]
"""
import argparse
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

    print(f"\ntotal gaps: {total_gaps}")
    return 1 if (args.strict and total_gaps) else 0


if __name__ == "__main__":
    sys.exit(main())
