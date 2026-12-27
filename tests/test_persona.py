import pytest

from bot_roulette.persona import (
    find_chat_ready_personas,
    find_enriched_personas,
    find_unfinished_personas,
    load_persona,
)


def test_load_persona(persona_config):
    spec = load_persona(persona_config)
    # No chat_ready key (an older folder): calibrated implies ready.
    assert (spec.name, spec.full_name, spec.parent, spec.voice_calibrated, spec.chat_ready) == (
        "Giulia", "Giulia Rossi", "giulia", True, True,
    )
    assert "Turin" in spec.core
    assert "INTERVIEW" in spec.scenarios and "PAIRED" not in spec.scenarios


def test_a_portrait_is_an_image_next_to_the_core(persona_config):
    assert load_persona(persona_config).portrait is None
    (persona_config.parent / "portrait.txt").write_text("not an image", encoding="utf-8")
    assert load_persona(persona_config).portrait is None
    (persona_config.parent / "portrait.jpg").write_bytes(b"jpeg")
    assert load_persona(persona_config).portrait == persona_config.parent / "portrait.jpg"


def test_finders_only_list_enriched_and_ready_personas(tmp_path, write_persona):
    write_persona(tmp_path, "anna", name="Anna")
    enriched = write_persona(tmp_path, "anna_20260101_000000", name="Anna", parent="anna", ready=False)
    ready = write_persona(tmp_path, "rosa_20260101_000000", name="Rosa", parent="rosa", calibrated=True)
    # Voice calibration skipped (no one to text): ready with its interview voice.
    lone = write_persona(tmp_path, "sara_20260101_000000", name="Sara", parent="sara", ready=True)
    # Nobody was developed from her root yet, unlike Anna's.
    unfinished = write_persona(tmp_path, "bea", name="Bea")
    assert find_enriched_personas(tmp_path) == [enriched, ready, lone]
    assert find_chat_ready_personas(tmp_path) == [ready, lone]
    assert find_unfinished_personas(tmp_path) == [unfinished]


def test_a_yaml_rewritten_between_two_reads_does_not_stop_the_finders(tmp_path, write_persona, monkeypatch):
    ready = write_persona(tmp_path, "rosa_1", name="Rosa", parent="rosa", calibrated=True)
    reads = []

    def load(config_path):
        reads.append(config_path)
        if reads.count(config_path) > 1:
            raise ValueError("half-written by a creation job")
        return load_persona(config_path)

    monkeypatch.setattr("bot_roulette.persona.spec.load_persona", load)
    assert find_chat_ready_personas(tmp_path) == [ready]


@pytest.mark.parametrize(
    "lines, expected",
    [
        ("name:\nfull_name:\nparent:\n", ("anna", "anna", "none")),  # left empty
        ("name: 1984\nparent: 2024\n", ("1984", "1984", "2024")),    # numbers, for YAML
    ],
)
def test_names_and_parent_are_always_text(tmp_path, write_persona, lines, expected):
    config = write_persona(tmp_path, "anna", name="Anna")
    config.write_text(f"{lines}core: anna.md\n", encoding="utf-8")
    spec = load_persona(config)
    assert (spec.name, spec.full_name, spec.parent) == expected


def test_load_persona_errors(tmp_path, write_persona):
    config = write_persona(tmp_path, "anna", name="Anna")
    (config.parent / "anna.md").unlink()
    with pytest.raises(FileNotFoundError):
        load_persona(config)
    config.write_text("name: Anna\n", encoding="utf-8")
    with pytest.raises(ValueError, match="core"):
        load_persona(config)
    # Another file in place of the YAML, the core for one.
    for text in ("=== WHO YOU ARE ===\nAnna, 30.", "Knows: a lot: too much", "- a\n- list"):
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="not a persona config"):
            load_persona(config)
