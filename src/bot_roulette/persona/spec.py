"""Persona loading from plain files (no registry, no JSON store).

A persona lives in its own folder (e.g. ``giulia/``) containing:

- ``<name>.yaml``      — the coordinating config (see below).
- ``<name>.md``        — the persona CORE (biography, personality, people,
  memories, texting style). Mutable: evolved by the Enricher (enrich.py).
- ``portrait.png``     — a passport photo (or .jpg, .webp), when one was
  drawn (see creation/appearance.py).

The YAML config:

.. code-block:: yaml

    name: Giulia
    full_name: Giulia Marchetti
    core: giulia.md            # relative to the YAML's folder
    parent: none               # persona this was enriched from ("none" = root)
    voice_calibrated: false    # true only after HOW YOU TEXT was rewritten
                               # from stranger chats
    chat_ready: false          # offered for chatting in the web app (the CLI
                               # takes any persona): voice-calibrated, or
                               # calibration was skipped because there was
                               # no one to text
    seed_traits: ...           # only if invented from scratch: the traits it
                               # was generated from, kept as a record

When the Enricher creates a new persona, it writes a new folder
(e.g. ``giulia_20260714_204800/``) with the enriched core, its field
notes and copies of the source's other files, except the ones that
belong to the source (its interview, looks exchange and older field
notes: see enrich._NOT_COPIED), and sets ``parent`` to the source
persona's folder name.
Persona folders therefore sit side by side in one folder (the apps use
``personas/``): that is the folder the finders below scan, and where
new and enriched personas are written.

The simulation machinery (hard rules, output format, prompt assembly)
lives in framework.py and is persona-agnostic. Scenarios are not
persona data: see scenarios.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .scenarios import DEFAULT_SCENARIOS

_PORTRAIT_FILES = ("portrait.png", "portrait.jpg", "portrait.webp")


@dataclass
class PersonaSpec:
    """Everything that defines one simulated person, loaded from files."""

    name: str                  # first name, used in prompts and UI
    full_name: str             # full name, used in the prompt header
    core: str                  # identity description (mutable, from .md)
    scenarios: dict[str, str]  # scenario name -> situation block
    config_path: Path | None = None  # path to the coordinating YAML
    parent: str = "none"       # persona this one was enriched from ("none" = root)
    voice_calibrated: bool = False  # HOW YOU TEXT rewritten from stranger chats
    chat_ready: bool = False   # offered for chatting (see find_chat_ready_personas)
    portrait: Path | None = None  # passport photo, if one was drawn


def load_persona(config_path: str | Path) -> PersonaSpec:
    """Load a persona from its coordinating YAML config file.

    Only ``core`` is required (a path to the core markdown file, relative
    to the YAML). Missing or left empty, ``name`` is the YAML's file name,
    ``full_name`` is ``name`` and ``parent`` is "none".
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Persona config not found: {config_path}")

    # A core (.md) given in place of its YAML ends up here too.
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ValueError(f"{config_path} is not a persona config: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError(f"{config_path} is not a persona config (a YAML file with a 'core' field)")
    base_dir = config_path.parent

    # Always text: YAML reads a key left empty as None and "name: 1984" as
    # a number. Handed on as they came, one such name made the web app
    # fail to list every persona, and an empty parent was neither a root
    # ("none") nor a folder to look up.
    name = str(cfg.get("name") or config_path.stem)
    full_name = str(cfg.get("full_name") or name)
    parent = str(cfg.get("parent") or "none")
    voice_calibrated = bool(cfg.get("voice_calibrated", False))
    # Calibrated implies ready (folders older than chat_ready lack the key).
    chat_ready = voice_calibrated or bool(cfg.get("chat_ready", False))

    # Core: required, resolved relative to the YAML file.
    core_rel = cfg.get("core")
    if not core_rel:
        raise ValueError(
            f"Persona config {config_path} is missing required 'core' field"
        )
    core_path = (base_dir / core_rel).resolve()
    if not core_path.exists():
        raise FileNotFoundError(f"Persona core not found: {core_path}")
    core = core_path.read_text(encoding="utf-8").strip()

    # Scenarios are not persona data: INTERVIEW is a shared constant and
    # PAIRED is generated per session (see scenarios.py).
    scenarios: dict[str, str] = dict(DEFAULT_SCENARIOS)

    portrait = next(
        (base_dir / f for f in _PORTRAIT_FILES if (base_dir / f).is_file()),
        None,
    )

    return PersonaSpec(
        name=name,
        full_name=full_name,
        core=core,
        scenarios=scenarios,
        config_path=config_path,
        parent=parent,
        voice_calibrated=voice_calibrated,
        chat_ready=chat_ready,
        portrait=portrait,
    )


def _load_personas(root: str | Path) -> list[tuple[Path, PersonaSpec]]:
    """Every persona in ``root`` with its config path, each read from disk
    once.

    Once, because a creation job may be rewriting a YAML meanwhile: a file
    that is unreadable for an instant is skipped here, but reading it again
    outside this ``except`` raised, and took down the chat being started.
    """
    found = []
    for cfg in sorted(Path(root).glob("*/*.yaml")):
        try:
            found.append((cfg, load_persona(cfg)))
        except Exception:
            continue
    return found


def load_enriched_personas(root: str | Path) -> list[tuple[Path, PersonaSpec]]:
    """The enriched personas in ``root`` (see find_enriched_personas) with
    their config paths."""
    return [(cfg, spec) for cfg, spec in _load_personas(root) if spec.parent != "none"]


def find_enriched_personas(root: str | Path) -> list[Path]:
    """All ENRICHED persona configs in the folder ``root``
    (``root/<persona>/<name>.yaml``).

    Enriched means interviewed and woven into a core (YAML ``parent`` is
    the v0.1 folder, not ``none``). That is enough to be a voice-calibration
    partner or a dataset speaker. A chat picker should only offer a subset —
    see ``find_chat_ready_personas``. Unreadable folders are skipped.
    """
    return [cfg for cfg, _ in load_enriched_personas(root)]


def find_unfinished_personas(root: str | Path) -> list[Path]:
    """The v0.1 roots nobody was developed from: their creation failed or
    was stopped before the enrichment, and creation.resume_development
    finishes them. A root whose creation is still running is one too.
    """
    personas = _load_personas(root)
    developed = {spec.parent for _, spec in personas}
    return [
        cfg for cfg, spec in personas
        if spec.parent == "none" and cfg.parent.name not in developed
    ]


def find_chat_ready_personas(root: str | Path) -> list[Path]:
    """Enriched personas that can be offered for chatting (``chat_ready``).

    That is every persona whose ``HOW YOU TEXT`` was rewritten from
    stranger chats, plus any whose voice calibration was skipped because
    there was no one to text: the first persona in an empty folder keeps
    its interview ``HOW YOU TEXT`` rather than wait for a second one (see
    enrich.calibrate_voice). A persona whose calibration failed or was
    stopped while partners existed stays out until a re-run succeeds.
    Chats should use this list; voice-partner picking uses
    ``find_enriched_personas``.
    """
    return [cfg for cfg, spec in load_enriched_personas(root) if spec.chat_ready]


