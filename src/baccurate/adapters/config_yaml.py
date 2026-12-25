from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode


class ConfigError(ValueError):
    """An error in YAML syntax or config structure."""


def _configuration_error(path: Path, config_key: str, message: str) -> ConfigError:
    return ConfigError(f"{path}: {config_key}: {message}")


def _reject_duplicate_keys(path: Path, node: Node, key_path: tuple[str, ...] = ()) -> None:
    if isinstance(node, MappingNode):
        seen: set[str] = set()
        for key_node, value_node in node.value:
            key = key_node.value if isinstance(key_node, ScalarNode) else "<non-scalar-key>"
            current_path = (*key_path, key)
            if key in seen:
                raise _configuration_error(
                    path,
                    ".".join(current_path),
                    "duplicate YAML key",
                )
            seen.add(key)
            _reject_duplicate_keys(path, value_node, current_path)
    elif isinstance(node, SequenceNode):
        for index, value_node in enumerate(node.value):
            _reject_duplicate_keys(path, value_node, (*key_path, str(index)))


def load_config_mapping(path: Path | str) -> Mapping[object, object]:
    """Load one YAML mapping with duplicate-key and source-aware syntax checks."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
        node = yaml.compose(text)
        if node is not None:
            _reject_duplicate_keys(source, node)
        value = yaml.safe_load(text)
    except ConfigError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise _configuration_error(source, "<yaml>", str(error)) from error

    if not isinstance(value, Mapping):
        raise _configuration_error(source, "<root>", "must be a YAML mapping")
    return value


def _format_config_key(key_path: tuple[str | int, ...]) -> str:
    parts = [str(part) for part in key_path if part != "[key]"]
    return ".".join(parts) if parts else "<root>"


def load_config_model[M: BaseModel](path: Path | str, model: type[M]) -> M:
    """Load a YAML config into a pydantic model, wrapping validation errors as ConfigError."""
    config_path = Path(path)
    mapping = load_config_mapping(config_path)
    try:
        return model.model_validate(mapping)
    except ValidationError as error:
        first = error.errors()[0]
        config_key = _format_config_key(first["loc"])
        raise _configuration_error(config_path, config_key, first["msg"]) from error
