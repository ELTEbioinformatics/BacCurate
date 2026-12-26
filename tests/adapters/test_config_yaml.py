"""Shared contract for loading YAML-backed BacCurate config."""

from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, model_validator

from baccurate.adapters.config_yaml import ConfigError, load_config_mapping, load_config_model


def test_config_mapping_rejects_malformed_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("schema_version: 1\nbroken: [\n", encoding="utf-8")

    with pytest.raises(ConfigError) as error:
        load_config_mapping(config_path)

    assert "<yaml>" in str(error.value)


def test_config_mapping_rejects_non_mapping_root(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- schema_version: 1\n", encoding="utf-8")

    with pytest.raises(ConfigError) as error:
        load_config_mapping(config_path)

    assert "<root>" in str(error.value)


def test_config_mapping_rejects_nested_duplicate_key(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "schema_version: 1\n"
        "targets:\n"
        "  host:\n"
        "    selected_attributes: {}\n"
        "    selected_attributes: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as error:
        load_config_mapping(config_path)

    assert "targets.host.selected_attributes" in str(error.value)


def test_config_mapping_error_identifies_its_source(tmp_path: Path) -> None:
    missing_config_path = tmp_path / "missing-config.yaml"

    with pytest.raises(ConfigError) as error:
        load_config_mapping(missing_config_path)

    assert str(missing_config_path) in str(error.value)


class _NestedTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool = True


class _SampleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: int
    targets: dict[str, _NestedTarget] = {}

    @model_validator(mode="after")
    def _reject_zero_version(self) -> "_SampleConfig":
        if self.schema_version == 0:
            raise ValueError("schema_version cannot be zero")
        return self


def test_load_config_model_loads_valid_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "schema_version: 4\ntargets:\n  host:\n    enabled: false\n", encoding="utf-8"
    )

    loaded = load_config_model(config_path, _SampleConfig)

    assert loaded == _SampleConfig(schema_version=4, targets={"host": _NestedTarget(enabled=False)})


def test_load_config_model_reports_path_and_dotted_key_on_validation_error(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "schema_version: 4\ntargets:\n  host:\n    unexpected: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as error:
        load_config_model(config_path, _SampleConfig)

    message = str(error.value)
    assert str(config_path) in message
    assert "targets.host.unexpected" in message


def test_load_config_model_formats_root_validation_error(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("schema_version: 0\n", encoding="utf-8")

    with pytest.raises(ConfigError) as error:
        load_config_model(config_path, _SampleConfig)

    message = str(error.value)
    assert str(config_path) in message
    assert "<root>" in message
