"""Validated config that selects BioSample attribute-value pairs during extraction."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from baccurate.adapters.config_yaml import ConfigError, load_config_model
from baccurate.targets import (
    COLLECTION_DATE_CATEGORY,
    FALLBACK_DATE_CATEGORY,
)

_TargetName = Literal["date", "iso", "host", "loc"]

# Sets the extracted TSV column order in tables.py.
EXTRACTION_TARGET_ORDER: tuple[str, ...] = get_args(_TargetName)

_TOKEN_BOUNDARIES = re.compile(r"[\W_]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class TargetMatch:
    """Category is only set for date matches."""

    target: str
    category: str = ""
    # Only true for `loc` matches found by value search.
    matched_by_value: bool = False


@dataclass(frozen=True, slots=True)
class SelectionEvent:
    """A finding from evaluating one raw attribute-value pair."""

    kind: str
    target: str
    family: str
    normalized_attribute: str
    normalized_value: str = ""


@dataclass(frozen=True, slots=True)
class SelectionDecision:
    """Target matches and review events for one unchanged BioSample attribute-value pair."""

    attribute: str
    value: str
    matches: tuple[TargetMatch, ...]
    events: tuple[SelectionEvent, ...]
    xml_element: str = ""


@dataclass(frozen=True, slots=True)
class _TargetRules:
    selected: Mapping[str, str]
    ignored: frozenset[str]
    discoveries: tuple[_DiscoveryRule, ...]
    value_rejections: tuple[_ValueRejectionRule, ...]


@dataclass(frozen=True, slots=True)
class _ValueRejectionRule:
    family: str
    exact: frozenset[str]
    whole_value_prefixes: tuple[str, ...] = ()
    explanation_prefixes: tuple[str, ...] = ()
    explanation_suffixes: frozenset[str] = frozenset()
    fuzzy_references: frozenset[str] = frozenset()

    def classify(self, normalized_value: str, presentation_value: str) -> str | None:
        if self.family == "universal_missing" and not normalized_value:
            return "rejected_value"
        if any(presentation_value.startswith(f"{prefix}:") for prefix in self.whole_value_prefixes):
            return "rejected_value"
        if normalized_value in self.exact or self._matches_explanation(
            normalized_value, presentation_value
        ):
            return "rejected_value"
        if not self.fuzzy_references:
            return None
        return _fuzzy_classification(normalized_value, self.fuzzy_references)

    def _matches_explanation(self, normalized_value: str, presentation_value: str) -> bool:
        allowed_suffixes = self.exact | self.explanation_suffixes
        for prefix in self.explanation_prefixes:
            if presentation_value.startswith(f"{prefix}:"):
                suffix = _normalize_rejection_value(presentation_value.removeprefix(f"{prefix}:"))
                if suffix in allowed_suffixes:
                    return True
            for separator in (" due to ", " because "):
                if normalized_value.startswith(f"{prefix}{separator}"):
                    suffix = normalized_value.removeprefix(f"{prefix}{separator}")
                    if suffix in allowed_suffixes:
                        return True
        return False


@dataclass(frozen=True, slots=True)
class _DiscoveryRule:
    family: str
    tokens: frozenset[str]
    phrases: tuple[str, ...]
    patterns: tuple[re.Pattern[str], ...]

    def matches(self, normalized_attribute: str) -> bool:
        tokens = frozenset(normalized_attribute.split())
        if tokens & self.tokens:
            return True
        padded = f" {normalized_attribute} "
        return any(f" {phrase} " in padded for phrase in self.phrases) or any(
            pattern.search(normalized_attribute) is not None for pattern in self.patterns
        )


@dataclass(frozen=True, slots=True)
class _LocationValueMatch:
    prefixes: tuple[str, ...]
    separators: tuple[str, ...]

    def matches(self, value: str) -> bool:
        normalized = _presentation_normalize(value)
        for prefix in self.prefixes:
            if not normalized.startswith(prefix):
                continue
            remainder = normalized[len(prefix) :].lstrip()
            for separator in self.separators:
                if remainder.startswith(separator) and remainder[len(separator) :].strip():
                    return True
        return False


@dataclass(frozen=True, slots=True)
class SelectionConfig:
    """Match raw attributes against reviewed per-target select/ignore/reject lists."""

    _targets: Mapping[str, _TargetRules]
    _universal_missing: _ValueRejectionRule
    _location_value_match: _LocationValueMatch | None

    @classmethod
    def load(cls, config_path: Path | str) -> Self:
        path = Path(config_path)
        schema = load_config_model(path, _SelectionConfigSchema)
        return cls(
            {
                target: target_schema.compile(target)
                for target, target_schema in schema.targets.items()
            },
            schema.universal_missing.compile("universal_missing"),
            schema.location_value_match.compile(path)
            if schema.location_value_match is not None
            else None,
        )

    def evaluate(self, *, attribute: str, value: str) -> SelectionDecision:
        normalized_attribute = normalize_for_matching(attribute)
        normalized_value = _normalize_rejection_value(value)
        presentation_value = _presentation_normalize(value)
        identified = [
            TargetMatch(target, self._targets[target].selected[normalized_attribute])
            for target in EXTRACTION_TARGET_ORDER
            if target in self._targets and normalized_attribute in self._targets[target].selected
        ]
        location_rules = self._targets.get("loc")
        if (
            self._location_value_match is not None
            and location_rules is not None
            and normalized_attribute not in location_rules.ignored
            and not any(match.target == "loc" for match in identified)
            and self._location_value_match.matches(value)
        ):
            identified.append(TargetMatch("loc", matched_by_value=True))
        events: list[SelectionEvent] = []
        matches = []
        for match in identified:
            rejection = self._universal_missing.classify(normalized_value, presentation_value)
            family = self._universal_missing.family
            if rejection is None:
                target_rejection = _target_rejection(
                    self._targets[match.target], normalized_value, presentation_value
                )
                if target_rejection is not None:
                    rejection, family = target_rejection
            if rejection is None:
                matches.append(match)
                continue
            events.append(
                SelectionEvent(
                    rejection,
                    match.target,
                    family,
                    normalized_attribute,
                    normalized_value,
                )
            )
            if rejection == "uncertain_rejection":
                matches.append(match)

        matched_targets = {match.target for match in identified}
        for target in EXTRACTION_TARGET_ORDER:
            target_rules = self._targets.get(target)
            if (
                target_rules is None
                or target in matched_targets
                or normalized_attribute in target_rules.ignored
            ):
                continue
            for discovery in target_rules.discoveries:
                if discovery.matches(normalized_attribute):
                    events.append(
                        SelectionEvent(
                            "unreviewed_attribute",
                            target,
                            discovery.family,
                            normalized_attribute,
                        )
                    )
                    break
        return SelectionDecision(attribute, value, tuple(matches), tuple(events))


def _target_rejection(
    target: _TargetRules, normalized_value: str, presentation_value: str
) -> tuple[str, str] | None:
    uncertain_family = None
    for family in target.value_rejections:
        outcome = family.classify(normalized_value, presentation_value)
        if outcome == "rejected_value":
            return outcome, family.family
        if outcome == "uncertain_rejection" and uncertain_family is None:
            uncertain_family = family.family
    if uncertain_family is not None:
        return "uncertain_rejection", uncertain_family
    return None


def _fuzzy_classification(normalized_value: str, references: frozenset[str]) -> str | None:
    """Apply whole-value fuzzy matching inside one closed vocabulary."""
    value_tokens = normalized_value.split()
    safe_matches = 0
    near_matches = 0
    for reference in references:
        reference_tokens = reference.split()
        if len(value_tokens) != len(reference_tokens):
            continue
        distances = []
        eligible = True
        for value_token, reference_token in zip(value_tokens, reference_tokens, strict=True):
            if value_token == reference_token:
                distances.append(0)
                continue
            if (
                not value_token.isalpha()
                or not reference_token.isalpha()
                or min(len(value_token), len(reference_token)) < 5
            ):
                eligible = False
                break
            distances.append(
                _optimal_string_alignment_distance_at_most_two(value_token, reference_token)
            )
        if not eligible or any(distance > 2 for distance in distances):
            continue
        total_distance = sum(distances)
        changed_words = sum(distance > 0 for distance in distances)
        if total_distance == 1 and changed_words == 1:
            safe_matches += 1
        elif total_distance == 2:
            near_matches += 1
    if safe_matches == 1:
        return "rejected_value"
    if safe_matches > 1 or near_matches:
        return "uncertain_rejection"
    return None


def _optimal_string_alignment_distance_at_most_two(left: str, right: str) -> int:
    """Return optimal string alignment distance, with values above two capped at three."""
    if abs(len(left) - len(right)) > 2:
        return 3
    previous_previous: list[int] | None = None
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
            if (
                previous_previous is not None
                and left_index > 1
                and right_index > 1
                and left_char == right[right_index - 2]
                and left[left_index - 2] == right_char
            ):
                current[-1] = min(current[-1], previous_previous[right_index - 2] + 1)
        if min(current) > 2:
            return 3
        previous_previous, previous = previous, current
    return min(previous[-1], 3)


def normalize_for_matching(value: str) -> str:
    normalized = _presentation_normalize(value)
    return " ".join(_TOKEN_BOUNDARIES.sub(" ", normalized).split())


def _presentation_normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    if len(normalized) >= 2 and normalized[0] == normalized[-1] and normalized[0] in "'\"":
        normalized = normalized[1:-1].strip()
    return " ".join(normalized.split())


def _normalize_rejection_value(value: str) -> str:
    normalized = normalize_for_matching(value)
    return normalized or _presentation_normalize(value)


_STRICT_MODEL = ConfigDict(extra="forbid", strict=True)
_DATE_CATEGORIES = {
    "collection": COLLECTION_DATE_CATEGORY,
    "fallback": FALLBACK_DATE_CATEGORY,
}


def _require_nonempty(value: str) -> str:
    if not value:
        raise ValueError("must be a non-empty string")
    return value


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _require_normalized_nonempty(value: str) -> str:
    if not normalize_for_matching(value):
        raise ValueError("must not be empty after normalization")
    return value


def _require_presentation_nonempty(value: str) -> str:
    if not _presentation_normalize(value):
        raise ValueError("must not be empty after normalization")
    return value


def _compile_regex(value: object) -> re.Pattern[str]:
    if not isinstance(value, str) or not value:
        raise ValueError("must be a non-empty string")
    try:
        return re.compile(value)
    except re.error as error:
        raise ValueError(f"invalid regular expression {value!r}: {error}") from error


_NonEmptyStr = Annotated[str, AfterValidator(_require_nonempty)]
_NonBlankStr = Annotated[str, AfterValidator(_require_nonblank)]
_NormalizedNonEmptyStr = Annotated[str, AfterValidator(_require_normalized_nonempty)]
_PresentationNonEmptyStr = Annotated[str, AfterValidator(_require_presentation_nonempty)]
_CompiledRegex = Annotated[re.Pattern[str], BeforeValidator(_compile_regex)]


def _unique_normalized_attributes(groups: Mapping[str, Sequence[str]], section: str) -> set[str]:
    seen: set[str] = set()
    for attributes in groups.values():
        for attribute in attributes:
            normalized = normalize_for_matching(attribute)
            if normalized in seen:
                raise ValueError(f"{section} repeats attribute {normalized!r}")
            seen.add(normalized)
    return seen


class _ValueRejectionSchema(BaseModel):
    model_config = _STRICT_MODEL

    exact: list[_NonEmptyStr] = Field(default_factory=list)
    observed_variants: list[_NonEmptyStr] = Field(default_factory=list)
    whole_value_prefixes: list[_NormalizedNonEmptyStr] = Field(default_factory=list)
    explanation_prefixes: list[_NormalizedNonEmptyStr] = Field(default_factory=list)
    explanation_suffixes: list[_NormalizedNonEmptyStr] = Field(default_factory=list)
    fuzzy: Literal["one_edit_unique"] | None = None

    def compile(self, family: str) -> _ValueRejectionRule:
        canonical_exact = frozenset(_normalize_rejection_value(v) for v in self.exact)
        observed = frozenset(_normalize_rejection_value(v) for v in self.observed_variants)
        return _ValueRejectionRule(
            family=family,
            exact=canonical_exact | observed,
            whole_value_prefixes=tuple(
                _presentation_normalize(v) for v in self.whole_value_prefixes
            ),
            explanation_prefixes=tuple(
                normalize_for_matching(v) for v in self.explanation_prefixes
            ),
            explanation_suffixes=frozenset(
                _normalize_rejection_value(v) for v in self.explanation_suffixes
            ),
            fuzzy_references=canonical_exact if self.fuzzy == "one_edit_unique" else frozenset(),
        )


class _DiscoverySchema(BaseModel):
    model_config = _STRICT_MODEL

    tokens: list[_NormalizedNonEmptyStr] = Field(default_factory=list)
    phrases: list[_NormalizedNonEmptyStr] = Field(default_factory=list)
    regex: list[_CompiledRegex] = Field(default_factory=list)

    def compile(self, family: str) -> _DiscoveryRule:
        return _DiscoveryRule(
            family=family,
            tokens=frozenset(normalize_for_matching(v) for v in self.tokens),
            phrases=tuple(normalize_for_matching(v) for v in self.phrases),
            patterns=tuple(self.regex),
        )


class _LocationValueMatchSchema(BaseModel):
    model_config = _STRICT_MODEL

    vocabulary_path: _NonBlankStr
    aliases: list[_PresentationNonEmptyStr] = Field(default_factory=list)
    separators: list[_NonEmptyStr] = Field(min_length=1)

    def compile(self, config_path: Path) -> _LocationValueMatch:
        vocabulary_path = Path(self.vocabulary_path)
        if not vocabulary_path.is_absolute():
            vocabulary_path = config_path.parent / vocabulary_path
        try:
            vocabulary_text = vocabulary_path.read_text(encoding="utf-8-sig")
        except OSError as error:
            raise ConfigError(
                f"{config_path}: location_value_match.vocabulary_path: "
                f"cannot read {vocabulary_path}: {error}"
            ) from error
        prefixes = {
            normalized
            for line in vocabulary_text.splitlines()
            if (normalized := _presentation_normalize(line))
        }
        if not prefixes:
            raise ConfigError(
                f"{config_path}: location_value_match.vocabulary_path: "
                f"{vocabulary_path} must not be empty"
            )
        prefixes.update(_presentation_normalize(alias) for alias in self.aliases)
        return _LocationValueMatch(
            prefixes=tuple(sorted(prefixes, key=lambda item: (-len(item), item))),
            separators=tuple(self.separators),
        )


class _TargetSchema(BaseModel):
    model_config = _STRICT_MODEL

    attribute_discovery: dict[_NonEmptyStr, _DiscoverySchema] = Field(default_factory=dict)
    selected_attributes: dict[_NonEmptyStr, list[_NormalizedNonEmptyStr]] = Field(
        default_factory=dict
    )
    ignored_attributes: dict[_NonEmptyStr, list[_NormalizedNonEmptyStr]] = Field(
        default_factory=dict
    )
    value_rejections: dict[_NonEmptyStr, _ValueRejectionSchema] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_attributes(self) -> Self:
        selected = _unique_normalized_attributes(self.selected_attributes, "selected_attributes")
        ignored = _unique_normalized_attributes(self.ignored_attributes, "ignored_attributes")
        overlap = selected & ignored
        if overlap:
            raise ValueError(f"attribute {sorted(overlap)[0]!r} is both selected and ignored")
        return self

    def compile(self, target: str) -> _TargetRules:
        categories = _DATE_CATEGORIES if target == "date" else {}
        selected = {
            normalize_for_matching(attribute): categories.get(family, "")
            for family, attributes in self.selected_attributes.items()
            for attribute in attributes
        }
        ignored = frozenset(
            normalize_for_matching(attribute)
            for attributes in self.ignored_attributes.values()
            for attribute in attributes
        )
        discoveries = tuple(
            discovery_schema.compile(family)
            for family, discovery_schema in self.attribute_discovery.items()
        )
        value_rejections = tuple(
            rejection_schema.compile(family)
            for family, rejection_schema in self.value_rejections.items()
        )
        return _TargetRules(selected, ignored, discoveries, value_rejections)


class _SelectionConfigSchema(BaseModel):
    model_config = _STRICT_MODEL

    schema_version: Literal[4]
    universal_missing: _ValueRejectionSchema = Field(default_factory=_ValueRejectionSchema)
    location_value_match: _LocationValueMatchSchema | None = None
    targets: dict[_TargetName, _TargetSchema]

    @field_validator("targets")
    @classmethod
    def _validate_date_categories(
        cls, targets: dict[_TargetName, _TargetSchema]
    ) -> dict[_TargetName, _TargetSchema]:
        date_target = targets.get("date")
        if date_target is not None:
            unknown = set(date_target.selected_attributes) - set(_DATE_CATEGORIES)
            if unknown:
                raise ValueError(
                    "date.selected_attributes has invalid date category "
                    f"{', '.join(sorted(unknown))!r}; expected collection or fallback"
                )
        return targets
