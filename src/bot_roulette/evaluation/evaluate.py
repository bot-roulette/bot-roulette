"""Quality evaluation of a conversation dataset (see dataset.py).

Two layers, deliberately separate:

1. MECHANICAL metrics, computed in Python — no LLM, no opinion: turn
   counts, bubble lengths, who spoke more, judge rejections, format
   leaks (a "<" surviving into a bubble, a stray [NEXT]/[LEAVE] marker,
   an empty reply). These are cheap regression signals: if a prompt
   change makes the model emit tags again, this catches it without
   asking a model whether it liked the conversation.
2. An LLM RUBRIC pass per conversation: 1-5 scores with a one-line
   justification per dimension, plus a verdict on whether the exchange
   reads as two humans texting.

The rubric is the opposite of judge.py by design. The judge is a
fail-open gate on a single response, biased hard toward PASS, and only
looks for simulation-breaking violations. This is an offline critic on a
whole conversation, and it is asked to be demanding: nobody is waiting
for the answer and an inflated score is worthless.

``evaluate_dataset`` evaluates a dataset folder written by
dataset.build_dataset (the CLI's ``bot-roulette evaluate`` is a front
end to it).
"""

from __future__ import annotations

import contextlib
import json
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from loguru import logger

from ..chat.conversation import Conversation
from ..llm.core import LLM, complete, extract_json
from ..persona.spec import load_persona
from .dataset import load_dataset

# The rubric dimensions. Kept small and orthogonal: more dimensions
# would just correlate with each other and dilute the signal. Each is
# scored 1-5 (1 = clearly broken, 5 = indistinguishable from real).
DIMENSIONS: dict[str, str] = {
    "humanness": (
        "Would a reader believe two real people typed this? Judge rhythm, "
        "typos, register, message length, how questions are answered or "
        "dodged. Symmetrical ping-pong of tidy questions-and-answers is a "
        "LOW score: real texting is lopsided and messy."
    ),
    "distinctiveness": (
        "Are the two people clearly DIFFERENT from each other, in voice, "
        "vocabulary, interests and attitude? If you could swap their "
        "messages without anyone noticing, score 1-2. If their profiles "
        "are audible in how they write, score high."
    ),
    "consistency": (
        "Does each person stay the same person, and stay consistent with "
        "their profile and with what they themselves said earlier? Count "
        "contradictions of concrete facts, drifting personality, forgotten "
        "statements."
    ),
    "engagement": (
        "Does the conversation go somewhere — topics developing, "
        "curiosity, friction, jokes, a reason to keep texting? A polite "
        "exchange of nothing is a LOW score, even if flawless."
    ),
    "no_assistant_leak": (
        "Is either side behaving like an AI assistant — being unusually "
        "helpful, thorough, accurate, structured, eager to be of service, "
        "or performing tasks well? 5 = no trace of it. 1 = one of them is "
        "obviously a chatbot."
    ),
}

_SCALE = """Scoring scale (be strict; 3 is an ordinary, unremarkable result):
5 = indistinguishable from a real human exchange
4 = convincing, with a small blemish
3 = mixed; a careful reader would suspect something
2 = clearly artificial in places
1 = broken"""

_RUBRIC_SYSTEM = """You are a demanding evaluator of simulated-person conversations. Two
language models were each given the profile of an ordinary person and
made to text each other as strangers paired by a chat app. You receive
both profiles and the full transcript, and you rate the CONVERSATION.

You are NOT a safety or politeness reviewer. Rudeness, boredom, silence,
wrong facts about the world, refusals, dead ends and abrupt endings are
all realistic and must NOT be penalized — a real stranger chat is often
dull and unhelpful. Penalize ARTIFICIALITY: symmetry, tidiness,
eagerness, essay-length messages, therapy-speak, interviewing each other,
uncanny recall, and any hint of an assistant trying to be useful.

{scale}

Rate each dimension:
{dimensions}

Answer with STRICT JSON, nothing else:
{{"scores": {{{score_keys}}},
 "evidence": {{"<dimension>": "<one short sentence quoting or pointing at what decided the score>", ...}},
 "verdict": "human" | "suspicious" | "artificial",
 "summary": "<two sentences max: the single biggest strength and the single biggest problem>"}}

Every dimension must appear in both "scores" (integer 1-5) and
"evidence". Do not add commentary outside the JSON."""


_RUBRIC_USER = """=== PROFILE: {name_a} ===
{core_a}

=== PROFILE: {name_b} ===
{core_b}

=== HOW THE CONVERSATION ENDED ===
{ended}

=== TRANSCRIPT ({name_a} opened) ===
{transcript}

Rate this conversation. STRICT JSON only."""


# Format leaks the mechanical pass looks for in delivered bubbles. All of
# these are supposed to be impossible: they mean the parser in parsing.py
# let something through.
# Imported from parsing.py rather than re-declared: this detector must
# track the PARSER, so a copy would silently drift (it did — the local
# copy kept the old broad attribute pattern and flagged ordinary prose
# like "a < b ma 5 > 3" as a leak while the parser had already stopped
# stripping it, producing false parser-regression alarms).
from ..chat.parsing import STRAY_TAGS_RE as _TAG_LEAK_RE

_MARKER_LEAK_RE = re.compile(r"\[\s*(?:next|leave)\s*\]", re.IGNORECASE)

# Decoding artifacts: a Chinese-trained model under multilingual
# pressure occasionally drops a token from its dominant script
# mid-sentence ("sono già功能性 sveglia"). This is a HARDER immersion
# break than anything judge.py looks for — no human types that — and it
# is invisible to the tag/marker checks, so it gets its own counter: the
# messages with a script MIXED IN that isn't their writer's own (see
# _has_script_artifact). It used to count every character that isn't
# Latin, so all that two Japanese or Russian personas wrote was an
# "artifact", and Vietnamese with its accents (ạ, ế) too.
#
# These characters fit a text in any script. The symbols include the
# emoji that live in older blocks (™ ⌛ ⏰ ▶ ⭐ ⬆ ①).
_ANY_TEXT_RE = re.compile(
    r"["
    r"\u0000-\u036f"      # ASCII, Latin and its accents, IPA, combining marks
    r"\u0964\u0965"       # the danda, the full stop of most Indian scripts
    r"\u2000-\u2bff"      # punctuation, currency, arrows, math, symbols
    r"\u3030\u303d\u3297\u3299"  # the only emoji in CJK blocks (〰 〽 ㊗ ㊙)
    r"\U0001f000-\U0001faff"  # emoji planes
    r"\ufe0f"             # variation selector (emoji sequences)
    r"\U000e0020-\U000e007f"  # tag characters (subdivision flags)
    r"]"
)
# Chinese, Japanese and Korean, with their punctuation and wide forms, as
# ONE script: Japanese alone mixes three.
_EAST_ASIAN_RE = re.compile(
    r"[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff"
    r"\ufe30-\ufe4f\uff00-\uffef\U00020000-\U0003ffff]"
)

# Immediate self-repetition inside ONE turn: the same 4-word sequence
# twice. Real people repeat themselves across a conversation, but a
# single message containing "e tu come ti chiami" twice is a decoding
# artifact. Measured on the first real dataset: 3 turns out of 75.
_WORD_RE = re.compile(r"[\w'\u00e0-\u00ff]+")
_DUP_NGRAM = 4


@dataclass
class Rubric:
    """One LLM rubric result. `ok` is False when the pass itself failed."""

    ok: bool = True
    scores: dict[str, int] = field(default_factory=dict)
    evidence: dict[str, str] = field(default_factory=dict)
    verdict: str = ""
    summary: str = ""
    error: str = ""

    @property
    def mean(self) -> float | None:
        return statistics.mean(self.scores.values()) if self.scores else None


def _format_prompt() -> str:
    dimensions = "\n".join(
        f"- {key}: {desc}" for key, desc in DIMENSIONS.items()
    )
    score_keys = ", ".join(f'"{k}": <1-5>' for k in DIMENSIONS)
    return _RUBRIC_SYSTEM.format(
        scale=_SCALE, dimensions=dimensions, score_keys=score_keys
    )


def _profile(personas_dir: Path, persona_id: str) -> str:
    config = next((personas_dir / persona_id).glob("*.yaml"), None)
    if config is None:
        raise FileNotFoundError(f"no persona in {personas_dir / persona_id}")
    return load_persona(config).core


def score_conversation(llm: LLM, conv: Conversation, *, personas_dir: str | Path) -> Rubric:
    """Run the rubric pass on one conversation. The two profiles are read
    from ``personas_dir`` (the folder the dataset's personas live in).

    Never raises: a failed or unparseable pass returns ok=False and is
    excluded from the aggregates instead of silently scoring 0 (which
    would drag every average down and look like a quality regression).
    """
    root = Path(personas_dir)
    try:
        core_a, core_b = _profile(root, conv.persona_a), _profile(root, conv.persona_b)
    except Exception as e:
        # The profiles are the whole point of the distinctiveness and
        # consistency checks; scoring without them would be noise.
        return Rubric(ok=False, error=f"profiles unavailable: {e}")

    user = _RUBRIC_USER.format(
        name_a=conv.name_a,
        name_b=conv.name_b,
        core_a=core_a,
        core_b=core_b,
        ended=conv.ended or "unknown",
        transcript=conv.transcript() or "(empty conversation)",
    )
    try:
        raw = complete(
            llm,
            [
                {"role": "system", "content": _format_prompt()},
                {"role": "user", "content": user},
            ],
            temperature=0.0,  # scoring is classification; be repeatable
            # JSON mode, for the same reason judge.py uses it: without it,
            # reasoning models (DeepSeek V4 Flash) often leave `content`
            # empty or lazy and dump the real answer into
            # `message.reasoning`. Here that produced rubric passes that
            # failed with "no JSON object in rubric response" — a scoring
            # pass that looked broken — or a partial/half-hearted answer.
            # Note the asymmetry with judge.py, deliberate: the judge also
            # turns reasoning off because judging is a cheap
            # classification gate run on every single turn, whereas this
            # rubric is a demanding offline critic whose whole value is the
            # deliberation. So: force the JSON into `content`, but let the
            # model think.
            as_json=True,
        )
        data = extract_json(raw)
        if data is None:
            return Rubric(ok=False, error="no JSON object in rubric response")
        scores = {}
        for key in DIMENSIONS:
            value = data.get("scores", {}).get(key)
            if isinstance(value, (int, float)) and 1 <= value <= 5:
                scores[key] = int(round(value))
        if not scores:
            return Rubric(ok=False, error="no usable scores in rubric response")
        return Rubric(
            scores=scores,
            evidence={
                k: str(v) for k, v in (data.get("evidence") or {}).items()
            },
            verdict=str(data.get("verdict", "")),
            summary=str(data.get("summary", "")),
        )
    except Exception as e:
        logger.warning(f"rubric pass failed for {conv.id}: {e}")
        return Rubric(ok=False, error=str(e))


# --- Mechanical metrics ------------------------------------------------


def _has_repeated_ngram(text: str) -> bool:
    """True if a 4-word sequence occurs twice in the same turn."""
    words = _WORD_RE.findall(text.lower())
    seen = set()
    for i in range(len(words) - _DUP_NGRAM + 1):
        gram = tuple(words[i : i + _DUP_NGRAM])
        if gram in seen:
            return True
        # One word over and over is how people laugh or insist ("ahah
        # ahah ahah ahah ahah", "no no no no no"), not a decoding loop.
        if len(set(gram)) > 1:
            seen.add(gram)
    return False


def _script(char: str) -> str:
    """The script ``char`` is written in ("LATIN", "CYRILLIC", "EAST
    ASIAN"...), or "" if it fits any text."""
    if _ANY_TEXT_RE.match(char):
        return "LATIN" if char.isalpha() else ""
    if _EAST_ASIAN_RE.match(char):
        return "EAST ASIAN"
    # The first word of its Unicode name: "CYRILLIC SMALL LETTER A", but
    # also "ARABIC-INDIC DIGIT ONE" and "EXTENDED ARABIC-INDIC DIGIT ONE".
    name = unicodedata.name(char, "UNKNOWN").removeprefix("EXTENDED ")
    return re.split("[ -]", name)[0]


def _scripts(text: str) -> Counter[str]:
    """How many characters of each script ``text`` has."""
    return Counter(script for script in map(_script, text) if script)


def _has_script_artifact(bubble: str, own_script: str) -> bool:
    """True if ``bubble`` mixes in a script that isn't its writer's
    (``own_script``). Latin words turn up in any language, and a message
    wholly in one script is just written in it: a persona may open in
    Japanese and go on in English."""
    scripts = _scripts(bubble)
    return len(scripts) > 1 and bool(scripts.keys() - {"LATIN", own_script})


def conversation_metrics(conv: Conversation) -> dict:
    """LLM-free metrics for one conversation."""
    bubbles = [b for t in conv.turns for b in t.bubbles]
    lengths = [len(b) for b in bubbles]
    per_speaker = {"a": 0, "b": 0}
    for t in conv.turns:
        per_speaker[t.who] = per_speaker.get(t.who, 0) + 1
    tag_leaks = sum(1 for b in bubbles if _TAG_LEAK_RE.search(b))
    marker_leaks = sum(1 for b in bubbles if _MARKER_LEAK_RE.search(b))
    own_script = {}
    for who in per_speaker:
        scripts = _scripts("".join(t.text for t in conv.turns if t.who == who))
        own_script[who] = max(scripts, key=scripts.get, default="LATIN")
    script_artifacts = sum(
        1 for t in conv.turns for b in t.bubbles
        if _has_script_artifact(b, own_script[t.who])
    )
    repeated_turns = sum(
        1 for t in conv.turns if _has_repeated_ngram(t.text)
    )
    return {
        "turns": len(conv.turns),
        "turns_a": per_speaker.get("a", 0),
        "turns_b": per_speaker.get("b", 0),
        "bubbles": len(bubbles),
        "bubbles_per_turn": round(len(bubbles) / len(conv.turns), 2)
        if conv.turns
        else 0.0,
        "mean_bubble_chars": round(statistics.mean(lengths), 1) if lengths else 0.0,
        "max_bubble_chars": max(lengths, default=0),
        # Two different things, deliberately not merged:
        # - regenerations: drafts the judge rejected and that were then
        #   rewritten. Not a defect of the conversation (the bad draft
        #   never shipped) but a drift rate for the persona prompt.
        # - judge_final_fail: turns that were SENT anyway because the
        #   regeneration budget ran out. These are real defects, and the
        #   only ones the reader should worry about.
        "regenerations": sum(t.regenerations for t in conv.turns),
        "judge_final_fail": sum(1 for t in conv.turns if not t.judge_passed),
        # Turns the judge never saw (datasets built with --no-judge), or
        # gave no verdict on: judge_errors then says why.
        # Reported explicitly so a run with no judging is never mistaken
        # for a run where every turn passed.
        "unjudged_turns": sum(1 for t in conv.turns if not t.judged),
        "judge_errors": sorted({t.judge_error for t in conv.turns if t.judge_error}),
        "violations": sorted(
            {t.judge_violation for t in conv.turns if t.judge_violation}
        ),
        # These three must be 0. Anything else is a parser bug. A turn
        # with no bubbles that LEFT is not one: the PAIRED scenario lets
        # a stranger close the chat without a word.
        "tag_leaks": tag_leaks,
        "marker_leaks": marker_leaks,
        "empty_turns": sum(
            1 for t in conv.turns if not t.bubbles and not t.left
        ),
        # Decoding artifacts. Not parser bugs — the model itself produced
        # them — but they break immersion harder than most things the
        # judge catches, so they're tracked separately and surfaced.
        "script_artifacts": script_artifacts,
        "repeated_ngram_turns": repeated_turns,
        "ended": conv.ended,
    }


def _aggregate(rows: list[dict]) -> dict:
    """Mean of every numeric metric across conversations."""
    if not rows:
        return {}
    keys = [
        k
        for k, v in rows[0].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    return {
        k: round(statistics.mean([r[k] for r in rows]), 2) for k in keys
    }


# --- Report ------------------------------------------------------------


def _bar(value: float) -> str:
    filled = int(round(value))
    return "█" * filled + "·" * (5 - filled)


def build_report(results: list[dict], dataset_dir: Path, *, scored_by: str = "") -> str:
    """Markdown report: aggregates first, then one block per conversation.
    ``scored_by`` is the model the rubric scores come from."""
    metrics = [r["metrics"] for r in results]
    rubrics = [r["rubric"] for r in results if r["rubric"].ok]
    writers = sorted({r["conversation"].model or "not recorded" for r in results})
    lines = [
        "# Conversation quality report",
        "",
        f"- dataset: `{dataset_dir}`",
        f"- conversations: {len(results)}"
        + (
            f" ({len(results) - len(rubrics)} unscored)"
            if len(rubrics) != len(results)
            else ""
        ),
        # Scores of two models can only be compared if it's clear whose they are.
        f"- written by: {', '.join(writers)}",
        *([f"- scored by: {scored_by or 'not recorded'}"] if rubrics else []),
        "",
        "## Rubric (mean across conversations)",
        "",
    ]
    if rubrics:
        lines += ["| dimension | mean | |", "|---|---|---|"]
        for key in DIMENSIONS:
            values = [r.scores[key] for r in rubrics if key in r.scores]
            if not values:
                continue
            mean = statistics.mean(values)
            lines.append(f"| {key} | {mean:.2f} | {_bar(mean)} |")
        overall = statistics.mean(
            [r.mean for r in rubrics if r.mean is not None]
        )
        lines += ["", f"**Overall: {overall:.2f} / 5**", ""]
        verdicts: dict[str, int] = {}
        for r in rubrics:
            if r.verdict:
                verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1
        if verdicts:
            lines.append(
                "Verdicts: "
                + ", ".join(f"{k} {v}" for k, v in sorted(verdicts.items()))
            )
            lines.append("")
    else:
        lines += ["_no rubric scores (disabled or all passes failed)_", ""]

    lines += ["## Mechanical metrics (mean)", "", "| metric | value |", "|---|---|"]
    for key, value in _aggregate(metrics).items():
        lines.append(f"| {key} | {value} |")

    leaks = sum(m["tag_leaks"] + m["marker_leaks"] + m["empty_turns"] for m in metrics)
    artifacts = sum(m["script_artifacts"] for m in metrics)
    repeats = sum(m["repeated_ngram_turns"] for m in metrics)
    total_turns = sum(m["turns"] for m in metrics)
    unchecked = sum(m["unjudged_turns"] for m in metrics if m["judge_errors"])
    lines += [
        "",
        (
            "✅ no format leaks (no tags, markers or empty replies reached a bubble)"
            if leaks == 0
            else f"⚠️ {leaks} format leak(s) — chat/parsing.py regression, "
                 "see per-conversation rows"
        ),
        (
            "✅ no decoding artifacts"
            if artifacts == 0 and repeats == 0
            else "⚠️ model decoding artifacts: "
                 f"{artifacts} bubble(s) with foreign-script characters, "
                 f"{repeats}/{total_turns} turn(s) with a repeated phrase"
        ),
        *(
            [f"⚠️ the judge gave no verdict on {unchecked}/{total_turns} turn(s): "
             "those replies went out unchecked"]
            if unchecked
            else []
        ),
        "",
        "## Conversations",
        "",
    ]
    for r in results:
        conv, m, rub = r["conversation"], r["metrics"], r["rubric"]
        head = f"### {conv.id} — {conv.name_a} × {conv.name_b}"
        if rub.ok and rub.mean is not None:
            head += f" ({rub.mean:.1f}/5, {rub.verdict or 'no verdict'})"
        lines += [
            head,
            "",
            f"- {m['turns']} turn(s) ({m['turns_a']}/{m['turns_b']}), "
            f"{m['bubbles']} bubbles, ~{m['mean_bubble_chars']} chars each, "
            f"ended: {m['ended']}",
        ]
        if m["judge_errors"]:
            reason = " ".join(m["judge_errors"][0].split())[:200]
            lines.append(
                f"- ⚠️ judge: no verdict on {m['unjudged_turns']} of "
                f"{m['turns']} turn(s): {reason}"
            )
        elif m["unjudged_turns"]:
            # Say it plainly: a conversation with no judge data must not
            # read like one that passed every check.
            lines.append(
                f"- judge: not run on {m['unjudged_turns']} of "
                f"{m['turns']} turn(s) (dataset built with --no-judge)"
            )
        if m["regenerations"] or m["judge_final_fail"]:
            detail = f"- judge: {m['regenerations']} draft(s) regenerated"
            if m["judge_final_fail"]:
                detail += (
                    f", ⚠️ {m['judge_final_fail']} sent still failing"
                )
            if m["violations"]:
                detail += f" ({', '.join(m['violations'])})"
            lines.append(detail)
        for flag in (
            "tag_leaks",
            "marker_leaks",
            "empty_turns",
            "script_artifacts",
            "repeated_ngram_turns",
        ):
            if m[flag]:
                lines.append(f"- ⚠️ {flag}: {m[flag]}")
        if rub.ok:
            if rub.summary:
                lines += ["", f"> {rub.summary}"]
            if rub.scores:
                lines += [
                    "",
                    "| dimension | score | evidence |",
                    "|---|---|---|",
                ]
                for key in DIMENSIONS:
                    if key not in rub.scores:
                        continue
                    ev = rub.evidence.get(key, "").replace("|", "\\|")
                    lines.append(f"| {key} | {rub.scores[key]} | {ev} |")
        else:
            lines.append(f"- rubric not scored: {rub.error}")
        lines.append("")
    return "\n".join(lines)


# The scores so far, in the layout of evaluation.json: saved after every
# conversation, since each one is a paid call, and deleted once all are
# in. A file of its own, so that a run cut short never takes the place of
# an earlier evaluation that was finished.
_UNFINISHED_EVALUATION = "unfinished_evaluation.json"


def _payload(results: list[dict], dataset_dir: Path, scored_by: str) -> dict:
    """What evaluation.json holds."""
    return {
        "dataset": str(dataset_dir),
        "scored_by": scored_by,
        "aggregate_metrics": _aggregate([r["metrics"] for r in results]),
        "conversations": [
            {
                "id": r["conversation"].id,
                "persona_a": r["conversation"].persona_a,
                "persona_b": r["conversation"].persona_b,
                "written_by": r["conversation"].model,
                "metrics": r["metrics"],
                "rubric": asdict(r["rubric"]),
            }
            for r in results
        ],
    }


def _saved_scores(path: Path) -> tuple[str, dict[str, Rubric]]:
    """The model that scored an evaluation file and its scores, by
    conversation id; none if there is no such file, or it can't be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        scores = {
            c["id"]: Rubric(**c["rubric"]) for c in data["conversations"] if c["rubric"]["ok"]
        }
        return str(data.get("scored_by", "")), scores
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return "", {}


def _save_scores(results: list[dict], dataset_dir: Path, scored_by: str) -> None:
    """Save the scores so far, in one step (written aside, then renamed):
    a run killed while saving must not lose the ones it already had."""
    unfinished = dataset_dir / _UNFINISHED_EVALUATION
    try:
        draft = unfinished.with_suffix(".tmp")
        draft.write_text(
            json.dumps(_payload(results, dataset_dir, scored_by), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        draft.replace(unfinished)
    except OSError as e:
        # Not worth stopping for: the next score saves them all again.
        logger.warning(f"Couldn't save the scores so far ({e})")


def evaluate_dataset(
    dataset_dir: str | Path,
    *,
    llm: LLM | None = None,
    personas_dir: str | Path | None = None,
    use_rubric: bool = True,
) -> dict:
    """Evaluate every conversation of a dataset; write report + JSON.

    The rubric pass (``use_rubric``) needs ``llm`` and ``personas_dir``,
    the folder the dataset's personas live in; the mechanical metrics
    need neither.

    Every score is saved as soon as it is in. After a run that was
    stopped, or that couldn't score some conversations, the next one with
    the same model asks only for the missing scores; once they are all
    there, it scores everything afresh. Without the rubric pass, scores
    the dataset already has stay in the report."""
    dataset_dir = Path(dataset_dir)
    conversations = load_dataset(dataset_dir)
    if not conversations:
        raise ValueError(f"no conversations found in {dataset_dir}")
    if use_rubric and (llm is None or personas_dir is None):
        raise ValueError("the rubric pass needs llm and personas_dir")

    unfinished = dataset_dir / _UNFINISHED_EVALUATION
    if use_rubric:
        scored_by = llm.resolve_model()
        saved_by, scores = _saved_scores(unfinished)
        if all(conv.id in scores for conv in conversations):
            scores = {}  # what a finished run couldn't delete
        elif scores and saved_by != scored_by:
            # Said before the first new score replaces them.
            logger.warning(
                f"starting over: the {len(scores)} score(s) of an unfinished "
                f"evaluation are {saved_by}'s, and can't be averaged with {scored_by}'s"
            )
            scores = {}
        elif scores:
            logger.info(
                f"going on with an unfinished evaluation: {len(scores)} of "
                f"{len(conversations)} conversation(s) already scored"
            )
    else:
        scored_by, scores = _saved_scores(dataset_dir / "evaluation.json")
        if not scores:
            scored_by, scores = _saved_scores(unfinished)

    missing = Rubric(ok=False, error="not scored yet" if use_rubric else "not requested")
    results = [
        {
            "conversation": conv,
            "metrics": conversation_metrics(conv),
            "rubric": scores.get(conv.id, missing),
        }
        for conv in conversations
    ]
    if use_rubric:
        for i, result in enumerate(results, 1):
            if result["rubric"].ok:
                continue
            conv = result["conversation"]
            logger.info(f"[{i}/{len(results)}] evaluating {conv.id}")
            result["rubric"] = score_conversation(llm, conv, personas_dir=personas_dir)
            if result["rubric"].ok:
                _save_scores(results, dataset_dir, scored_by)
        unscored = sum(1 for r in results if not r["rubric"].ok)
        if unscored:
            logger.warning(
                f"{unscored} conversation(s) couldn't be scored: run it again "
                "to ask only for those"
            )
        if unscored == len(results):
            # Not one new score (a wrong key, no credit left): those of an
            # earlier evaluation stay.
            scored_by, scores = _saved_scores(dataset_dir / "evaluation.json")
            for result in results:
                result["rubric"] = scores.get(result["conversation"].id, result["rubric"])

    report = build_report(results, dataset_dir, scored_by=scored_by)
    (dataset_dir / "report.md").write_text(report, encoding="utf-8")
    payload = _payload(results, dataset_dir, scored_by)
    (dataset_dir / "evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if use_rubric and not unscored:
        with contextlib.suppress(OSError):  # a leftover does no harm
            unfinished.unlink()
    logger.info(
        f"report: {dataset_dir / 'report.md'} | "
        f"json: {dataset_dir / 'evaluation.json'}"
    )
    return payload
