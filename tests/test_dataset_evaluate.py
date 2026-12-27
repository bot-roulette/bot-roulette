import json
import random

import pytest

from bot_roulette.chat import Conversation, Turn, run_conversation
from bot_roulette.evaluation import build_dataset, evaluate_dataset, load_dataset
from bot_roulette.evaluation.evaluate import conversation_metrics

RUBRIC = json.dumps({
    "scores": {"humanness": 4, "distinctiveness": 3, "consistency": 5,
               "engagement": 4, "no_assistant_leak": 5},
    "evidence": {"humanness": "messy"}, "verdict": "human", "summary": "fine",
})


@pytest.fixture
def pair(tmp_path, write_persona):
    root = tmp_path / "personas"
    a = write_persona(root, "anna_1", name="Anna", parent="anna", calibrated=True)
    b = write_persona(root, "rosa_1", name="Rosa", parent="rosa", calibrated=True)
    return root, a, b


def test_a_conversation_alternates_speakers(pair, make_llm, reply):
    _, a, b = pair
    llm, fake = make_llm("- story A", "- story B", reply(text="ciao [NEXT] tutto ok?"), reply(text="si"))
    conv = run_conversation(llm, a, b, conv_id="c1", max_turns=2, use_judge=False)
    assert [(t.who, t.bubbles) for t in conv.turns] == [("a", ["ciao", "tutto ok?"]), ("b", ["si"])]
    assert conv.ended == "turn_limit" and "story A" in conv.scenario_a
    # B is told exactly what A's bubbles said.
    assert fake.requests[3]["messages"][-1]["content"] == "ciao\ntutto ok?"


def test_dataset_then_evaluation(pair, make_llm, reply, tmp_path):
    root, a, b = pair
    out = tmp_path / "datasets" / "run"
    llm, _ = make_llm("- story A", "- story B", reply(text="ciao"))
    build_dataset(llm, [a, b], out_dir=out, max_turns=1, use_judge=False, rng=random.Random(0))
    assert [(c.id, c.model) for c in load_dataset(out)] == [("conv_0001", "test-model")]
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["model"] == "test-model"

    metrics_only = evaluate_dataset(out, use_rubric=False)
    assert metrics_only["aggregate_metrics"]["turns"] == 1
    assert (out / "report.md").exists() and (out / "evaluation.json").exists()

    llm, fake = make_llm(RUBRIC)
    llm.model = "other-model"
    scored = evaluate_dataset(out, llm=llm, personas_dir=root)
    rubric = scored["conversations"][0]["rubric"]
    assert rubric["ok"] and rubric["verdict"] == "human"
    assert "Turin" in fake.requests[0]["messages"][1]["content"]  # profiles read from root
    # Which model wrote it, and which one scored it.
    assert (scored["conversations"][0]["written_by"], scored["scored_by"]) == ("test-model", "other-model")
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "- written by: test-model\n- scored by: other-model\n" in report


def test_a_dataset_never_replaces_another(pair, make_llm, reply, tmp_path):
    _, a, b = pair
    out = tmp_path / "run"
    llm, _ = make_llm("- story A", "- story B", reply())
    build_dataset(llm, [a, b], out_dir=out, max_turns=1, use_judge=False)
    llm, fake = make_llm()
    with pytest.raises(ValueError, match="already holds a dataset"):
        build_dataset(llm, [b, a], out_dir=out, max_turns=1)
    assert fake.requests == [] and len(load_dataset(out)) == 1


def test_a_turn_the_judge_couldn_t_check_is_not_one_it_passed(pair, make_llm, reply, tmp_path):
    _, a, b = pair
    out = tmp_path / "run"
    llm, _ = make_llm("- story A", "- story B", reply(), RuntimeError("no JSON here"), reply(), '{"passed": true}')
    build_dataset(llm, [a, b], out_dir=out, max_turns=2)
    (conv,) = load_dataset(out)
    assert [(t.judged, t.judge_error) for t in conv.turns] == [(False, "no JSON here"), (True, "")]
    evaluate_dataset(out, use_rubric=False)
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "the judge gave no verdict on 1/2 turn(s)" in report
    assert "no verdict on 1 of 2 turn(s): no JSON here" in report and "--no-judge" not in report


def test_an_evaluation_that_was_stopped_goes_on_from_there(pair, make_llm, reply, tmp_path):
    root, a, b = pair
    out = tmp_path / "run"
    llm, _ = make_llm(*["- story A", "- story B", reply()] * 2)
    build_dataset(llm, [a, b], out_dir=out, repeats=2, max_turns=1, use_judge=False)

    def calls_to_score_all(*outcomes, model="test-model", **options):
        llm, fake = make_llm(*outcomes)
        llm.model = model
        result = evaluate_dataset(out, llm=llm, personas_dir=root, **options)
        assert all(c["rubric"]["ok"] for c in result["conversations"])
        return len(fake.requests)

    with pytest.raises(KeyboardInterrupt):
        calls_to_score_all(RUBRIC, KeyboardInterrupt())
    # Only the missing score is asked for.
    assert calls_to_score_all(RUBRIC) == 1
    assert not list(out.glob("unfinished_*"))
    # Finished scores aren't thrown away by a look at the metrics alone,
    # nor by a run that gets no new one...
    assert calls_to_score_all(use_rubric=False) == 0
    assert calls_to_score_all(*[RuntimeError("no credit left")] * 2) == 2
    # ...asked for again, they are all given afresh...
    with pytest.raises(KeyboardInterrupt):
        calls_to_score_all(RUBRIC, KeyboardInterrupt())
    # ...and another model's are never mixed in.
    assert calls_to_score_all(RUBRIC, RUBRIC, model="other-model") == 2


def test_a_person_is_never_paired_with_their_own_rebuild(pair, write_persona, make_llm, reply, tmp_path):
    root, a, b = pair
    rebuilt = write_persona(root, "anna_2", name="Anna", parent="anna", calibrated=True)
    llm, _ = make_llm(*["- story A", "- story B", reply()] * 2)
    out = build_dataset(llm, [a, rebuilt, b], out_dir=tmp_path / "run", max_turns=1, use_judge=False)
    assert [(c.persona_a, c.persona_b) for c in load_dataset(out)] == [("anna_1", "rosa_1"), ("anna_2", "rosa_1")]
    with pytest.raises(ValueError, match="2 different people"):
        build_dataset(llm, [a, rebuilt], out_dir=tmp_path / "none")


@pytest.mark.parametrize(
    "metric, bubbles, count",
    [
        ("script_artifacts", ["sono già功能性 sveglia", "ciao"], 1),
        ("script_artifacts", ["я работаю в 功能性 офисе", "привет"], 1),
        # Written in their own language, Latin words included...
        ("script_artifacts", ["うん、元気だよ", "Netflix見た？"], 0),
        # ...or in two, a message each...
        ("script_artifacts", ["привет", "hi! do you speak english?"], 0),
        # ...or in Latin letters with other accents than Western Europe's.
        ("script_artifacts", ["chào bạn, khỏe không? 🙂"], 0),
        ("repeated_ngram_turns", ["e tu come ti chiami? e tu come ti chiami?"], 1),
        ("repeated_ngram_turns", ["ahah ahah ahah ahah ahah"], 0),
    ],
)
def test_decoding_artifacts_are_told_from_ordinary_texting(metric, bubbles, count):
    turns = [
        Turn(index=i, who="a", name="A", state="", thoughts="", bubbles=[bubble])
        for i, bubble in enumerate(bubbles)
    ]
    conv = Conversation(id="c1", persona_a="a", persona_b="b", name_a="A", name_b="B",
                        moment="", scenario_a="", scenario_b="", turns=turns)
    assert conversation_metrics(conv)[metric] == count


def test_the_rubric_needs_a_model_and_the_personas(pair, make_llm, reply, tmp_path):
    _, a, b = pair
    out = tmp_path / "run"
    llm, _ = make_llm("- story A", "- story B", reply())
    build_dataset(llm, [a, b], out_dir=out, max_turns=1, use_judge=False)
    with pytest.raises(ValueError, match="needs llm and personas_dir"):
        evaluate_dataset(out)


@pytest.mark.parametrize(
    "name_a, name_b, file_name",
    [
        ("Anna", "Rosa", "conv_0001_Anna__Rosa.json"),
        ("Anna Maria", 'Rosa/Bea: "?"', "conv_0001_Anna_Maria__Rosa_Bea.json"),
    ],
)
def test_conversation_file_names_are_safe_for_any_name(name_a, name_b, file_name):
    conv = Conversation(id="conv_0001", persona_a="a", persona_b="b", name_a=name_a,
                        name_b=name_b, moment="", scenario_a="", scenario_b="")
    assert conv.file_name() == file_name
