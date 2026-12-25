"""Validation and normalization tests for SelectionConfig.load."""

from pathlib import Path

import pytest

from baccurate.adapters.config_yaml import ConfigError
from baccurate.extraction.selection import SelectionConfig


def _write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "selection.yaml"
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("body", "expected_fragment"),
    [
        ("schema_version: 3\ntargets: {}\n", "schema_version"),
        ("schema_version: 4\ntargets:\n  host:\n    unexpected: true\n", "targets.host.unexpected"),
        ("schema_version: 4\ntargets:\n  unknown_target: {}\n", "targets"),
        (
            "schema_version: 4\ntargets:\n  host:\n    selected_attributes:\n      '': [host]\n",
            "selected_attributes",
        ),
        (
            "schema_version: 4\ntargets:\n  host:\n    selected_attributes:\n      identity: ['---']\n",
            "selected_attributes",
        ),
        (
            "schema_version: 4\ntargets:\n  host:\n    selected_attributes:\n"
            "      a: [host_taxid]\n      b: [host taxid]\n",
            "targets.host",
        ),
        (
            "schema_version: 4\ntargets:\n  host:\n    ignored_attributes:\n"
            "      a: [host_age]\n      b: [host age]\n",
            "targets.host",
        ),
        (
            "schema_version: 4\ntargets:\n  host:\n"
            "    selected_attributes:\n      identity: [host]\n"
            "    ignored_attributes:\n      other: [Host]\n",
            "targets.host",
        ),
        (
            "schema_version: 4\ntargets:\n  date:\n"
            "    selected_attributes:\n      other: [collection_date]\n",
            "targets",
        ),
        (
            "schema_version: 4\ntargets:\n  host:\n    attribute_discovery:\n"
            "      bad:\n        regex: ['[unclosed']\n",
            "regex",
        ),
        (
            "schema_version: 4\nuniversal_missing:\n  fuzzy: invalid_mode\ntargets: {}\n",
            "universal_missing.fuzzy",
        ),
        (
            "schema_version: 4\nlocation_value_match:\n"
            "  vocabulary_path: missing.txt\n  separators: [':']\ntargets: {}\n",
            "location_value_match.vocabulary_path",
        ),
        (
            "schema_version: 4\nlocation_value_match:\n"
            "  vocabulary_path: vocab.txt\n  separators: []\ntargets: {}\n",
            "location_value_match.separators",
        ),
    ],
)
def test_selection_config_rejects_invalid_config(
    tmp_path: Path, body: str, expected_fragment: str
) -> None:
    path = _write_config(tmp_path, body)

    with pytest.raises(ConfigError) as error:
        SelectionConfig.load(path)

    message = str(error.value)
    assert str(path) in message
    assert expected_fragment in message


def test_selection_config_rejects_empty_location_vocabulary(tmp_path: Path) -> None:
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n   \n", encoding="utf-8")
    path = _write_config(
        tmp_path,
        "schema_version: 4\n"
        "location_value_match:\n"
        "  vocabulary_path: vocab.txt\n"
        "  separators: [':']\n"
        "targets: {}\n",
    )

    with pytest.raises(ConfigError) as error:
        SelectionConfig.load(path)

    assert str(path) in str(error.value)
    assert "location_value_match.vocabulary_path" in str(error.value)


def test_location_aliases_keep_punctuation_unlike_attribute_names(tmp_path: Path) -> None:
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("France\n", encoding="utf-8")
    path = _write_config(
        tmp_path,
        "schema_version: 4\n"
        "location_value_match:\n"
        "  vocabulary_path: vocab.txt\n"
        "  aliases: ['U.S.A.']\n"
        "  separators: [':']\n"
        "targets:\n"
        "  loc:\n"
        "    selected_attributes:\n"
        "      place: ['geo_loc_name']\n",
    )
    config = SelectionConfig.load(path)

    matched = config.evaluate(attribute="free_note", value="U.S.A.: Texas")
    unmatched = config.evaluate(attribute="free_note", value="u s a: Texas")
    attr_matched = config.evaluate(attribute="geo.loc.name", value="Paris")

    assert [(m.target, m.matched_by_value) for m in matched.matches] == [("loc", True)]
    assert unmatched.matches == ()
    assert [(m.target, m.matched_by_value) for m in attr_matched.matches] == [("loc", False)]
