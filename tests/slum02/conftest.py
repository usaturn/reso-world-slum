"""Isolate slum02 tests from the production AR runtime config (migration state)."""
import json

import pytest

from modeling.slum02 import ar_runtime


@pytest.fixture(autouse=True)
def _empty_ar_runtime_config(tmp_path_factory, monkeypatch):
    config = tmp_path_factory.mktemp("ar-runtime-config") / "ar-runtime-v1.json"
    config.write_text(json.dumps({"schemaVersion": 1, "enabled_keys": [], "layout": "layout.json",
                                  "manifest": "slum02.json", "registry": "ar-ads-displays-v1.json"}))
    monkeypatch.setattr(ar_runtime, "CONFIG_PATH", config)
