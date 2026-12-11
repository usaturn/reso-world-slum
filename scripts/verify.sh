#!/usr/bin/env bash
# このリポジトリの検証の入口。CI（.github/workflows/ci.yml のジョブ verify）とローカルが同じものを実行する。
# test_project_root_is_slum02 は checkout のディレクトリ名が slum02 であることを前提にするので除外する。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv run --locked pytest --deselect tests/slum02/test_scaffold.py::test_project_root_is_slum02 "$@"
