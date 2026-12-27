import io
import shutil
import sys

import httpx
import pytest
from openai import APIConnectionError

from bot_roulette import LLM, load_persona
from bot_roulette_cli import main as cli

COMMANDS = ("chat", "assist", "cv", "random", "enrich", "dataset", "evaluate")
RANDOM = ["random", "--first-name", "Anna", "--surname", "Rossi", "--sex", "female", "--country", "Italy"]


def reply(text):
    return f"<state>calm</state>\n<thoughts>mah</thoughts>\n<reply>{text}</reply>"


def run(argv, capsys):
    """Run the command; returns (exit code or SystemExit message, stdout, stderr)."""
    try:
        cli.main(argv)
        code = 0
    except SystemExit as e:
        code = e.code
    except KeyboardInterrupt:  # let through, it would end the whole test run
        code = "KeyboardInterrupt"
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def fake_llm(home, monkeypatch):
    def install(*replies):
        fake = home.FakeClient(*replies)
        monkeypatch.setattr(cli, "make_llm", lambda: LLM(fake, "test-model"))
        return fake

    return install


def test_help_lists_every_command(capsys):
    code, out, _ = run(["--help"], capsys)
    assert code == 0
    for command in COMMANDS:
        assert command in out


@pytest.mark.parametrize("command", COMMANDS)
def test_help_needs_no_key_and_no_config(command, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BOT_ROULETTE_HOME", str(tmp_path))  # empty folder
    code, out, _ = run([command, "--help"], capsys)
    assert code == 0 and "usage: bot-roulette" in out


def test_a_missing_key_points_at_the_home_env(home, capsys):
    code, _, _ = run(["chat", str(home.anna)], capsys)
    assert "OPENROUTER_API_KEY and MODEL not set" in code
    assert str(home.path / ".env") in code


def test_chat(home, fake_llm, monkeypatch, capsys):
    fake = fake_llm("- an entry story", reply("uno [NEXT] due"))
    answers = iter(["ciao", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    code, out, _ = run(["chat", str(home.anna), "--no-judge"], capsys)
    assert code == 0
    assert "--- Chatting with Anna" in out
    assert "Anna: uno\ndue" in out
    assert out.rstrip().endswith("--- Conversation ended ---")
    assert len(fake.requests) == 2


def test_chat_goes_on_when_stdout_has_no_emoji(home, fake_llm, monkeypatch):
    fake_llm("- an entry story", reply("ciao 😂"))
    answers = iter(["ciao", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")  # as when piped, on Windows
    monkeypatch.setattr(sys, "stdout", stdout)
    cli.main(["chat", str(home.anna), "--no-judge"])
    stdout.flush()
    out = stdout.buffer.getvalue().decode("cp1252")
    assert "Anna: ciao ?" in out and out.rstrip().endswith("--- Conversation ended ---")


def test_ctrl_c_while_the_persona_answers_ends_the_chat(home, fake_llm, monkeypatch, capsys):
    fake_llm("- an entry story", KeyboardInterrupt())
    monkeypatch.setattr("builtins.input", lambda prompt="": "ciao")
    code, out, _ = run(["chat", str(home.anna), "--no-judge"], capsys)
    assert code == 0 and out.rstrip().endswith("--- Conversation ended ---")


def test_a_failed_reply_can_be_asked_for_again(home, fake_llm, monkeypatch, capsys):
    down = [RuntimeError("the model is down")] * 3  # every attempt at one reply
    fake = fake_llm("- an entry story", *down, reply("eccomi"))
    answers = iter(["ciao", "", "/quit"])  # Enter alone sends it again
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    code, out, _ = run(["chat", str(home.anna), "--no-judge"], capsys)
    assert code == 0 and "no reply: the model is down" in out and "Anna: eccomi" in out
    assert [m["content"] for m in fake.requests[-1]["messages"][1:]] == ["ciao"]


def test_a_model_call_that_fails_is_told_in_one_line(home, fake_llm, capsys):
    fake_llm(APIConnectionError(request=httpx.Request("POST", "http://localhost/v1")))
    code, _, _ = run(["chat", str(home.anna)], capsys)
    assert code == "the model call failed: Connection error."


def test_ctrl_c_in_a_long_run_is_told_in_one_line(home, fake_llm, capsys):
    fake_llm("NAME: Anna | FULL_NAME: Anna Rossi\n\nAnna, 30. Languages: English.", KeyboardInterrupt())
    code, _, err = run(RANDOM, capsys)
    assert code == 130 and err.endswith("--- stopped ---\n") and "Traceback" not in err


@pytest.mark.parametrize(
    "argv, problem",
    [
        (["chat", "personas/anna_1"], "is a folder: did you mean"),
        (["assist", "personas", "--task", "x"], "is a folder: give a persona's YAML file"),
        (["chat", "personas/anna_1/anna.md"], "is not a persona config"),
        (["enrich", "personas/anna_1"], "is a folder: did you mean"),
        (["evaluate", "personas", "--no-rubric"], "no conversations found in personas"),
        (["cv", "--pdf", "personas"], "no PDF file at personas"),
        (["cv", "--pdf", "config.yaml"], "this PDF can't be read"),
    ],
)
def test_a_wrong_path_is_explained(home, fake_llm, monkeypatch, argv, problem, capsys):
    fake = fake_llm()
    monkeypatch.chdir(home.path)
    code, _, err = run(argv, capsys)
    assert code == 2 and problem in err
    assert fake.requests == []


def test_assist(home, fake_llm, capsys):
    fake = fake_llm(
        "- a task story", reply("cover letter pls"), "Sure! Here's a draft.", reply("[LEAVE]")
    )
    code, out, _ = run(
        ["assist", str(home.anna), "--task", "write a cover letter", "--no-judge"], capsys
    )
    assert code == 0
    assert "Anna: cover letter pls" in out and "Assistant: Sure! Here's a draft." in out
    assert out.rstrip().endswith("--- Anna closed the assistant ---")
    assert "write a cover letter" in fake.requests[0]["messages"][1]["content"]
    # The assistant: the same model, a plain prompt, only what Anna typed.
    assistant_call = fake.requests[2]["messages"]
    assert assistant_call[0]["content"] == "You are a helpful assistant."
    assert assistant_call[1:] == [{"role": "user", "content": "cover letter pls"}]
    assert {r["model"] for r in fake.requests} == {"test-model"}


def test_dataset_then_evaluate(home, fake_llm, capsys):
    fake_llm("- story A", "- story B", reply("ciao"))
    code, out, _ = run(["dataset", "--turns", "1", "--no-judge", "--seed", "1"], capsys)
    assert code == 0
    (run_dir,) = (home.path / "datasets").iterdir()
    assert f"bot-roulette evaluate {run_dir}" in out

    code, out, _ = run(["evaluate", str(run_dir), "--no-rubric"], capsys)
    assert code == 0 and "Report saved" in out
    assert (run_dir / "report.md").exists()


def test_a_dataset_needs_two_personas(home, capsys):
    code, _, err = run(["dataset", "--personas", "anna_1"], capsys)
    assert code == 2 and "need at least 2 enriched personas" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["dataset", "--repeats", "0"],
        ["dataset", "--turns", "-3"],
        ["assist", "anna.yaml", "--task", "x", "--turns", "0"],
        ["cv", "--pdf", "cv.pdf", "--max-turns", "0"],
        RANDOM + ["--max-turns", "many"],
    ],
)
def test_counts_start_at_one(argv, capsys):
    code, _, err = run(argv, capsys)
    assert code == 2 and f"argument {argv[-2]}: must be a whole number from 1 up" in err


def test_enrich_with_no_one_to_text_makes_the_persona_ready(home, fake_llm, capsys):
    shutil.rmtree(home.rosa.parent)
    home.anna.write_text(
        home.anna.read_text(encoding="utf-8").replace("calibrated: true", "calibrated: false"),
        encoding="utf-8",
    )
    fake_llm()
    assert run(["enrich", str(home.anna)], capsys)[0] == 0
    assert load_persona(home.anna).chat_ready
    # Again, there is nothing it can do: that is still an error.
    assert "did not rewrite HOW YOU TEXT" in run(["enrich", str(home.anna)], capsys)[0]


def test_a_developed_root_is_not_resumed(home, fake_llm, capsys):
    fake = fake_llm()
    code, _, _ = run(["enrich", str(home.anna_root)], capsys)
    assert "already developed" in code
    assert fake.requests == []


def test_config_problems_are_reported_by_name(home, fake_llm, capsys):
    config = home.path / "config.yaml"
    config.write_text(
        config.read_text(encoding="utf-8").replace("interview_questions:", "intervew_questions:"),
        encoding="utf-8",
    )
    code, _, _ = run(RANDOM, capsys)
    assert "intervew_questions" in code


def test_random_builds_the_persona_it_is_given(home, fake_llm, monkeypatch, capsys):
    fake_llm()
    captured = {}
    monkeypatch.setattr(cli, "build_random_persona", lambda llm, **kwargs: captured.update(kwargs))
    code, _, _ = run(RANDOM + ["--chat-language", "English", "--seed", "3"], capsys)
    assert code == 0
    identity = captured["identity"]
    assert (identity.first_name, identity.sex, identity.chat_language) == ("Anna", "female", "English")
    assert captured["seed"] == 3


def test_new_personas_get_a_portrait_when_env_names_an_image_model(home, fake_llm, monkeypatch, capsys):
    fake_llm()
    captured = {}
    monkeypatch.setattr(cli, "build_random_persona", lambda llm, **kwargs: captured.update(kwargs))
    assert run(RANDOM, capsys)[0] == 0
    assert captured["image_model"] is None

    env = home.path / ".env"
    env.write_text("IMAGE_MODEL=img/model\n", encoding="utf-8")
    code, _, _ = run(RANDOM, capsys)
    assert "add OPENROUTER_API_KEY" in code and str(env) in code

    env.write_text("IMAGE_MODEL=img/model\nOPENROUTER_API_KEY=sk-or-x\n", encoding="utf-8")
    assert run(RANDOM, capsys)[0] == 0
    image_model = captured["image_model"]
    assert (image_model.model, image_model.api_key) == ("img/model", "sk-or-x")


def test_portraits_can_come_from_your_own_image_server(home, fake_llm, monkeypatch, capsys):
    fake_llm()
    captured = {}
    monkeypatch.setattr(cli, "build_random_persona", lambda llm, **kwargs: captured.update(kwargs))
    env = home.path / ".env"
    server = "IMAGE_MODEL=z-image-turbo\nIMAGE_BASE_URL=http://127.0.0.1:8888/v1\n"
    env.write_text(server, encoding="utf-8")
    assert run(RANDOM, capsys)[0] == 0  # no OpenRouter key needed
    image_model = captured["image_model"]
    assert (image_model.base_url, image_model.model, image_model.api_key) == (
        "http://127.0.0.1:8888/v1", "z-image-turbo", ""
    )

    env.write_text(server + "OPENROUTER_API_KEY=sk-or-x\nIMAGE_API_KEY=img-key\n", encoding="utf-8")
    assert run(RANDOM, capsys)[0] == 0
    assert captured["image_model"].api_key == "img-key"  # never the OpenRouter key

    env.write_text(server.replace("http://", ""), encoding="utf-8")
    code, _, _ = run(RANDOM, capsys)
    assert "IMAGE_BASE_URL" in code and str(env) in code


@pytest.mark.parametrize(
    "argv, problem",
    [
        (RANDOM[:5], "--sex"),  # who the persona is can't be left out
        (RANDOM + ["--first-name", "  "], "--first-name can't be empty"),
    ],
)
def test_random_needs_a_usable_identity(home, argv, problem, capsys):
    code, _, err = run(argv, capsys)
    assert code == 2 and problem in err


def test_the_home_env_wins_over_the_os_environment(home, monkeypatch, capsys):
    (home.path / ".env").write_text("OPENROUTER_API_KEY=sk-from-env\nMODEL=from/env\n", encoding="utf-8")
    monkeypatch.setenv("MODEL", "7440")  # a stray system-wide variable
    code, _, _ = run(["dataset", "--personas", "nobody"], capsys)  # loads .env, then stops
    assert code == 2
    assert cli.make_llm().resolve_model() == "from/env"


def test_a_local_server_needs_only_a_model(home, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-os")
    (home.path / ".env").write_text("LLM_BASE_URL=http://localhost:1234/v1\n", encoding="utf-8")
    code, _, _ = run(["chat", str(home.anna)], capsys)
    assert code.startswith("MODEL not set") and str(home.path / ".env") in code

    monkeypatch.setenv("MODEL", "qwen2.5-vl-7b-instruct")
    llm = cli.make_llm()
    llm.client._refresh_api_key()
    assert str(llm.client.base_url) == "http://localhost:1234/v1/"
    assert llm.resolve_model() == "qwen2.5-vl-7b-instruct"
    assert llm.client.auth_headers == {"Authorization": "Bearer no-key"}  # never the system-wide key

    monkeypatch.setenv("LLM_BASE_URL", "localhost:1234/v1")
    with pytest.raises(SystemExit, match="LLM_BASE_URL"):
        cli.make_llm()
