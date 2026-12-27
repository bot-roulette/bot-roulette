"""The development pipeline: persona v0.1 -> chat-ready persona.

Shared by both persona sources (cv_parser.build_persona_from_cv and
random_persona.build_random_persona): ask the v0.1 root what it looks
like and draw its portrait (appearance.py), interview it in the
INTERVIEW scenario, then enrich it into a new folder and calibrate its
voice against stranger chats (enrich.enrich_persona). resume_development
finishes a root whose run died or was stopped.
"""

import contextlib
import json
from datetime import datetime
from pathlib import Path

from loguru import logger

from ..chat.engine import Persona
from ..config import CreationConfig
from ..llm.core import LLM
from ..llm.images import ImageModel
from ..persona.spec import load_enriched_personas
from .appearance import describe_appearance, draw_portrait
from .enrich import enrich_persona
from .interviewer import Interviewer

# The interview so far, saved after every answer and deleted once the
# transcript is written. It holds the persona's own history, so that a
# resumed run picks up both sides: the persona remembers what it said and
# felt, the interviewer what it asked. The name keeps it apart from the
# finished transcripts (interview_*.json), which are reused as they are.
_UNFINISHED_INTERVIEW = "unfinished_interview.json"


def develop_persona(
    llm: LLM,
    config_path: Path,
    *,
    creation: CreationConfig,
    max_turns: int | None = None,
    image_model: ImageModel | None = None,
) -> Path:
    """Development pipeline: persona v0.1 -> looks, interviewed, enriched,
    voice-calibrated (when another persona exists to text), chat-ready.
    Source-agnostic: works on any root persona folder, whether it came
    from a CV or was generated from scratch.

    Returns the YAML config path of the ENRICHED persona folder. The root
    v0.1 folder is kept as the lineage parent but is not meant for chatting.
    `max_turns` (interview questions) defaults to
    creation.interview_questions. With an `image_model`, the persona also
    gets a passport photo, drawn from its looks (see appearance.py).

    If the run fails or is stopped, the root folder stays on disk with
    its looks and as much of the interview as there was, and the log says
    how to finish the persona (see resume_development).
    """
    config_path = Path(config_path)
    if max_turns is None:
        max_turns = creation.interview_questions
    try:
        return _develop(
            llm, config_path, max_turns=max_turns, creation=creation,
            image_model=image_model,
        )
    except BaseException:
        # Already developed, it was stopped in the last stage, voice
        # calibration, which says how to finish it (see enrich.py): the
        # command to resume the root would be refused.
        if _developed_into(config_path) is None:
            logger.warning(
                f"{config_path.parent.name} was not finished; resume it with "
                f"resume_development (command line: bot-roulette enrich "
                f"{config_path})"
            )
        raise


def _developed_into(root_config: Path) -> Path | None:
    """The enriched persona a v0.1 root was already developed into."""
    root_dir = Path(root_config).resolve().parent
    for cfg, spec in load_enriched_personas(root_dir.parent):
        if spec.parent == root_dir.name:
            return cfg
    return None


def _restore_interview(persona: Persona, unfinished: Path) -> int:
    """Give ``persona`` back the interview an earlier run left
    unfinished, if any; returns how many questions it has answered."""
    if unfinished.exists():
        try:
            persona.restore_history(json.loads(unfinished.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            logger.warning(f"Can't read {unfinished.name} ({e}): the interview starts over")
    return sum(1 for m in persona.history if m["role"] == "assistant")


def _save_interview(persona: Persona, unfinished: Path) -> None:
    """Save the interview so far, in one step (written aside, then
    renamed): a run killed while saving must not lose the last good copy."""
    try:
        draft = unfinished.with_suffix(".tmp")
        draft.write_text(
            json.dumps(persona.history[1:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        draft.replace(unfinished)
    except OSError as e:
        # Not worth losing the interview for: the next answer saves it all again.
        logger.warning(f"Couldn't save the interview so far ({e})")


def _develop(
    llm: LLM,
    config_path: Path,
    *,
    max_turns: int,
    creation: CreationConfig,
    image_model: ImageModel | None,
) -> Path:
    # The looks first, into the v0.1 core: the interview and every later
    # stage see the face the portrait shows. A resumed run keeps the
    # looks and the portrait it already has.
    looks = describe_appearance(llm, config_path)
    if image_model is not None:
        draw_portrait(image_model, config_path, looks)

    # Interview against the v0.1 persona. If a transcript already exists
    # in the folder (an earlier run that died after the interview), reuse
    # it instead of paying for a new one. If the run died during the
    # interview, go on from the last answer: it is by far the longest
    # stage (three calls per question), and an outage at question 30 of 40
    # used to throw all of it away.
    existing = sorted(config_path.parent.glob("interview_*.json"))
    if existing:
        transcript_path = existing[-1]
        logger.info(f"--- Reusing existing transcript: {transcript_path.name} ---")
    else:
        persona = Persona(llm, config_path=config_path, scenario="INTERVIEW")
        unfinished = config_path.parent / _UNFINISHED_INTERVIEW
        answered = _restore_interview(persona, unfinished)
        if answered:
            logger.info(
                f"--- Resuming the interview ({answered} of {max_turns} "
                "questions already answered) ---"
            )
        else:
            logger.info(f"--- Interviewing persona ({max_turns} questions) ---")
        interview = Interviewer(llm, max_turns=max_turns)(
            persona, after_answer=lambda: _save_interview(persona, unfinished)
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        transcript_path = (
            config_path.parent / f"interview_{config_path.stem}_{timestamp}.json"
        )
        transcript_path.write_text(
            json.dumps(interview, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(f"Interview transcript saved to {transcript_path}")
        with contextlib.suppress(OSError):  # a leftover does no harm
            unfinished.unlink()

    # Enrichment (field notes -> enriched folder) then voice calibration,
    # both inside enrich_persona.
    enriched_dir = enrich_persona(llm, config_path, transcript_path, creation=creation)
    return enriched_dir / config_path.name


def resume_development(
    llm: LLM,
    root_config: Path,
    *,
    creation: CreationConfig,
    image_model: ImageModel | None = None,
) -> Path:
    """Finish a v0.1 root whose creation run died or was stopped.

    Runs develop_persona on the root: it reuses the root's looks and
    interview, going on with one that was cut short, then enriches and
    calibrates. Refuses a root that was already developed (a second run
    would create a duplicate person); calibrate or rebuild the enriched
    folder instead. Returns the enriched persona's YAML config path.
    """
    developed = _developed_into(root_config)
    if developed is not None:
        raise ValueError(
            f"{Path(root_config).resolve().parent.name} was already developed "
            f"into {developed.parent.name}: calibrate its voice or rebuild it "
            f"instead (command line: bot-roulette enrich {developed} "
            "[--rebuild])"
        )
    return develop_persona(llm, root_config, creation=creation, image_model=image_model)
