#!/usr/bin/env python3
"""Render and validate vLLM-Moet agent recipes from recipes/CATALOG.yaml.

Single source of truth -> two generated outputs:
  1. recipes/catalog.json   (structured feed for https://thepiratelab.com)
  2. README.md              (between BEGIN/END RECIPES TABLE and ARCHIVED TABLE markers)

Usage:
  python3 tools/render_recipes.py --update   # rewrite catalog.json and README.md tables
  python3 tools/render_recipes.py --check    # validate schema, links, and up-to-date outputs (CI)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_YAML = os.path.join(ROOT, "recipes", "CATALOG.yaml")
CATALOG_JSON = os.path.join(ROOT, "recipes", "catalog.json")
README_MD = os.path.join(ROOT, "README.md")

RECIPES_BEGIN = "<!-- BEGIN RECIPES TABLE -->"
RECIPES_END = "<!-- END RECIPES TABLE -->"
ARCHIVED_BEGIN = "<!-- BEGIN ARCHIVED TABLE -->"
ARCHIVED_END = "<!-- END ARCHIVED TABLE -->"

REQUIRED_RECIPE_KEYS = {
    "id", "name", "model", "hardware", "arch", "status", "blog_url",
    "recipe_doc", "reference_doc", "latest_benchmark", "docker",
    "hf_models", "host_requirements", "headline", "agent_prompt",
}
REQUIRED_DOCKER_KEYS = {"ghcr_image", "local_tag", "dockerfile", "launcher"}
REQUIRED_HEADLINE_KEYS = {
    "decode_c1", "decode_multi", "prefill", "kv_context", "quality_gate", "short_summary",
}
FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)
MAX_CELL = 400


def load_catalog() -> dict:
    with open(CATALOG_YAML, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError("recipes/CATALOG.yaml must be a mapping")
    return data


def validate_catalog(data: dict) -> list[str]:
    errors: list[str] = []
    recipes = data.get("recipes")
    if not isinstance(recipes, list) or not recipes:
        return ["recipes/CATALOG.yaml: 'recipes' must be a non-empty list"]

    seen_ids: set[str] = set()
    for i, rec in enumerate(recipes):
        prefix = f"recipes[{i}]"
        if not isinstance(rec, dict):
            errors.append(f"{prefix}: entry must be a mapping")
            continue
        rid = rec.get("id", f"#{i}")
        prefix = f"recipe '{rid}'"
        missing = REQUIRED_RECIPE_KEYS - set(rec)
        if missing:
            errors.append(f"{prefix}: missing keys {sorted(missing)}")
            continue
        if rid in seen_ids:
            errors.append(f"{prefix}: duplicate id")
        seen_ids.add(rid)

        docker = rec["docker"]
        if not isinstance(docker, dict):
            errors.append(f"{prefix}: docker must be a mapping")
        else:
            d_miss = REQUIRED_DOCKER_KEYS - set(docker)
            if d_miss:
                errors.append(f"{prefix}: docker missing keys {sorted(d_miss)}")
            for path_key in ("dockerfile", "launcher"):
                rel = docker.get(path_key, "")
                if rel and not os.path.exists(os.path.join(ROOT, rel)):
                    errors.append(f"{prefix}: docker.{path_key} not found: {rel}")

        headline = rec["headline"]
        if not isinstance(headline, dict):
            errors.append(f"{prefix}: headline must be a mapping")
        else:
            h_miss = REQUIRED_HEADLINE_KEYS - set(headline)
            if h_miss:
                errors.append(f"{prefix}: headline missing keys {sorted(h_miss)}")

        for path_key in ("recipe_doc", "reference_doc", "latest_benchmark"):
            rel = rec[path_key]
            if not os.path.exists(os.path.join(ROOT, rel)):
                errors.append(f"{prefix}: {path_key} not found: {rel}")

        # Verify recipe markdown frontmatter stays aligned with CATALOG.yaml
        rdoc_path = os.path.join(ROOT, rec["recipe_doc"])
        if os.path.exists(rdoc_path):
            text = open(rdoc_path, encoding="utf-8").read()
            m = FRONTMATTER_RE.match(text)
            if not m:
                errors.append(f"{prefix}: {rec['recipe_doc']} missing YAML frontmatter")
            else:
                fm = yaml.safe_load(m.group(1)) or {}
                for k, expected in (
                    ("id", rid),
                    ("ghcr_image", rec["docker"]["ghcr_image"]),
                    ("dockerfile", rec["docker"]["dockerfile"]),
                    ("launcher", rec["docker"]["launcher"]),
                    ("blog_url", rec["blog_url"]),
                ):
                    if fm.get(k) != expected:
                        errors.append(
                            f"{prefix}: {rec['recipe_doc']} frontmatter '{k}'={fm.get(k)!r} "
                            f"!= CATALOG.yaml {expected!r}"
                        )

        hf_models = rec["hf_models"]
        if not isinstance(hf_models, list) or not hf_models:
            errors.append(f"{prefix}: hf_models must be a non-empty list")

    archived = data.get("archived", [])
    if not isinstance(archived, list):
        errors.append("archived must be a list")
    else:
        for i, item in enumerate(archived):
            for k in ("name", "status", "doc", "note"):
                if k not in item:
                    errors.append(f"archived[{i}]: missing key '{k}'")
            if "doc" in item and not os.path.exists(os.path.join(ROOT, item["doc"])):
                errors.append(f"archived[{i}]: doc not found: {item['doc']}")

    return errors


def render_recipes_table(data: dict) -> str:
    rows = [
        "| model | hardware | headline results | recipe & blog |",
        "|---|---|---|---|",
    ]
    for rec in data["recipes"]:
        links = (
            f"[recipe]({rec['recipe_doc']}) · "
            f"[blog]({rec['blog_url']}) · "
            f"[doc]({rec['reference_doc']})"
        )
        cells = [
            f"**{rec['name']}**",
            rec["hardware"],
            rec["headline"]["short_summary"],
            links,
        ]
        for c in cells:
            if len(c) > MAX_CELL:
                raise ValueError(f"recipe '{rec['id']}' table cell exceeds {MAX_CELL} chars: {c[:60]}")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render_archived_table(data: dict) -> str:
    rows = [
        "| line | status | reference |",
        "|---|---|---|",
    ]
    for item in data.get("archived", []):
        cells = [
            f"**{item['name']}**",
            item["status"],
            f"[{item['doc']}]({item['doc']}) — {item['note']}",
        ]
        for c in cells:
            if len(c) > MAX_CELL:
                raise ValueError(f"archived '{item['name']}' cell exceeds {MAX_CELL} chars")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def replace_block(text: str, begin: str, end: str, body: str) -> str:
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    replacement = f"{begin}\n{body}\n{end}"
    if not pattern.search(text):
        raise ValueError(f"missing marker pair {begin} ... {end} in README.md")
    return pattern.sub(lambda _: replacement, text, count=1)


def build_json(data: dict) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate and render recipes/CATALOG.yaml")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--update", action="store_true", help="Write recipes/catalog.json and README.md tables")
    mode.add_argument("--check", action="store_true", help="Verify catalog, JSON feed, and README.md are in sync")
    args = ap.parse_args(argv)

    data = load_catalog()
    errors = validate_catalog(data)
    if errors:
        for e in errors:
            print(f"render_recipes: ERROR: {e}", file=sys.stderr)
        return 1

    want_json = build_json(data)
    readme_in = open(README_MD, encoding="utf-8").read()
    readme_out = replace_block(readme_in, RECIPES_BEGIN, RECIPES_END, render_recipes_table(data))
    readme_out = replace_block(readme_out, ARCHIVED_BEGIN, ARCHIVED_END, render_archived_table(data))

    if args.update:
        with open(CATALOG_JSON, "w", encoding="utf-8") as fh:
            fh.write(want_json)
        with open(README_MD, "w", encoding="utf-8") as fh:
            fh.write(readme_out)
        print(f"render_recipes: updated {os.path.relpath(CATALOG_JSON, ROOT)} and README.md ({len(data['recipes'])} recipes)")
        return 0

    stale = []
    if not os.path.exists(CATALOG_JSON) or open(CATALOG_JSON, encoding="utf-8").read() != want_json:
        stale.append("recipes/catalog.json")
    if readme_out != readme_in:
        stale.append("README.md")
    if stale:
        print(
            "render_recipes: stale generated file(s): " + ", ".join(stale)
            + " — run `python3 tools/render_recipes.py --update`",
            file=sys.stderr,
        )
        return 1

    print(f"render_recipes OK ({len(data['recipes'])} active recipes, {len(data.get('archived', []))} archived)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
