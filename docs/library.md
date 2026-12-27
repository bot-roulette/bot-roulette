# Library and code

Using bot-roulette from Python, what a persona folder holds, and how the
repository is organized.

## Using it as a library

`pip install .` from the repository root installs only the library. It
reads no environment variables and no files of its own: you build the
model it talks to and hand it in, and you say where personas live.

```python
from loguru import logger
from bot_roulette import (
    ASSISTANT_OPENING_NUDGE, LLM, Assistant, ImageModel, Persona, PersonaIdentity,
    build_random_persona, live_assistant_scenario, live_paired_scenario,
    load_config, load_persona,
)

logger.enable("bot_roulette")   # optional: the library is quiet by default

llm = LLM.openrouter(api_key="sk-or-...", model="deepseek/deepseek-v4.1-flash-1017")
# or on any OpenAI-compatible server, e.g. a local one:
# llm = LLM.openai_compatible("http://localhost:11434/v1", "qwen2.5vl:7b")

# Chat with a persona in the stranger scenario, generated for right now.
config = "personas/giulia_<timestamp>/giulia.yaml"
scene = live_paired_scenario(llm, load_persona(config).core)
giulia = Persona(llm, config, scenario_text=scene)
answer = giulia("ciao! come va?")
print(answer.reply, answer.state, answer.thoughts, sep="\n")

# Watch her use an AI assistant (the same model) to get a task done.
task = "write a cover letter for a job at a nursery school"
scene = live_assistant_scenario(llm, load_persona(config).core, task)
giulia = Persona(llm, config, scenario="ASSISTANT", scenario_text=scene)
assistant = Assistant(llm)
text = ASSISTANT_OPENING_NUDGE
for _ in range(15):
    answer = giulia(text)
    print("Giulia:", answer.reply)
    if answer.left:
        break
    text = assistant(answer.reply)
    print("Assistant:", text)

# Create and develop a new persona inside a personas folder.
settings = load_config("my_config.yaml")   # creation: + random_personas:, see config.yaml
new_persona = build_random_persona(
    llm, root="personas", creation=settings.creation,
    random_personas=settings.random_personas,
    identity=PersonaIdentity(first_name="Anna", surname="Rossi", sex="female", country="Italy"),
    # optional: a passport photo of her, portrait.png in her folder
    image_model=ImageModel.openrouter(api_key="sk-or-...", model="google/gemini-3.1-flash-image"),
    # or on a server that follows OpenAI's image API, e.g. a local one:
    # image_model=ImageModel.openai_compatible("http://127.0.0.1:8888/v1", "z-image-turbo"),
)
```

`LLM` takes any OpenAI-compatible client (`LLM(client, model)`); the
model may also be a zero-argument callable, resolved before every call,
for programs that switch models while they run.
`LLM.openai_compatible(base_url, model, api_key=None)` builds one for a
server's address; without a key it sends a placeholder, never a key
from the environment. An `LLM` also says
how a request asks its server for JSON (`json_format`; a server that
refuses it is asked in the older JSON mode, then not at all), for no
reasoning (`reasoning_off`) and for web search (`web_search`, only the
AI assistant asks for it): `LLM.openrouter` sets OpenRouter's fields;
elsewhere reasoning is left to the server, unless you set the switch
yours takes, e.g. `llm.reasoning_off = {"chat_template_kwargs":
{"enable_thinking": False}}` for a Qwen3 model on vLLM or llama.cpp,
and there is no web search.

The public API is everything in `bot_roulette.__all__`, plus what each
area of the library exports (see [Modules](#modules)): e.g.
`from bot_roulette.chat import Persona, run_conversation`. The CLI and
the web app use nothing else.

## Persona folder layout

```
personas/
  giulia/                       # root v0.1 (parent: none) — interviewed, never chatted with
    giulia.yaml                 # config: name, full_name, core, parent (and seed_traits, if invented)
    giulia.md                   # the core: biography, looks, personality, voice
    appearance_giulia_*.json    # asked what it looks like, before the interview
    portrait.png                # passport photo (with IMAGE_MODEL), copied into the enriched folder
    unfinished_interview.json   # the interview so far, to go on from if the run fails (deleted once complete)
    interview_giulia_*.json     # interview transcript(s)
  giulia_20260714_212108/       # enriched (parent: giulia) — this is what you chat with
    giulia.yaml
    giulia.md                   # enriched core
    portrait.png
    field_notes_*.md            # analyst field notes from the interview
    voice_calibration/          # stranger chats used to rewrite HOW YOU TEXT
    generation_log.txt          # pipeline log (web-created personas; git-ignored: it holds local paths)
```

## The repository

The repository holds three projects:

| Project | Folder | What it is |
|---|---|---|
| `bot-roulette` | [`src/bot_roulette/`](../src/bot_roulette) | The library: personas, the chat engine, the consistency judge, persona creation, datasets and evaluation. No CLI, no web server, no `.env`. |
| `bot-roulette-cli` | [`cli/`](../cli) | The `bot-roulette` command, built on the library. |
| `bot-roulette-web` | [`webapp/`](../webapp) | The web app (`bot-roulette-web`), built on the library. |

Both apps use only the library's public API, `bot_roulette` and its
areas (`bot_roulette.chat`, `bot_roulette.llm`...), never the
modules inside an area; the library knows nothing about them. Tests
enforce both.

## Modules

The library, [`src/bot_roulette/`](../src/bot_roulette), is split into
areas. Each one builds only on the areas listed above it, and a test
enforces that order. Each area's `__init__` exports its API; everything
is also importable straight from `bot_roulette`.

```
src/bot_roulette/
├── __init__.py           the public API, re-exported from the areas below
├── llm/                  the model; knows nothing about personas
│   ├── core.py             LLM (client + model), completion helper, cancellation, JSON extraction
│   ├── openrouter.py       key check, model catalog, model-id check (free calls)
│   ├── openai_compatible.py  the same checks for any OpenAI-compatible server (its model list)
│   └── images.py           ImageModel: the image model that draws portraits (OpenRouter, or OpenAI's image API)
├── config.py             settings models and strict loader (creation, random_personas)
├── persona/              what a persona is
│   ├── spec.py             loading persona folders; finding enriched / chat-ready / unfinished personas
│   └── scenarios.py        INTERVIEW constant + per-session PAIRED entry stories and ASSISTANT task stories
├── chat/                 talking to a persona
│   ├── engine.py           Persona: one conversation with one persona
│   ├── framework.py        hard rules, response style, output format, prompt assembly
│   ├── parsing.py          the model's <state>/<thoughts>/<reply> output, bubbles, markers
│   ├── judge.py            fail-open consistency judge (JSON-mode verdict on each reply)
│   ├── conversation.py     two personas texting each other, headless
│   └── assistant.py        the plain AI assistant a persona uses in the ASSISTANT scenario
├── creation/             making personas
│   ├── pipeline.py         develop_persona: looks → interview → enrichment → voice calibration; resume
│   ├── appearance.py       the persona's looks, asked before the interview, and its portrait
│   ├── interviewer.py      AVP-style life interviewer
│   ├── enrich.py           transcript → field notes → enriched core; voice calibration; rebuild
│   ├── cv_parser.py        CV → persona v0.1, then the pipeline
│   └── random_persona.py   random persona v0.1 (seed traits + generator LLM), then the pipeline
└── evaluation/           offline quality checks
    ├── dataset.py          batches of persona-to-persona conversations, written to disk
    └── evaluate.py         mechanical metrics + LLM rubric → report.md, evaluation.json
```

The apps:

| File | Role |
|---|---|
| `cli/bot_roulette_cli/main.py` | The `bot-roulette` command: `chat`, `assist`, `cv`, `random`, `enrich`, `dataset`, `evaluate` |
| `webapp/bot_roulette_web/server.py` | FastAPI web server: persona picker, chat WebSocket, persona creation jobs, settings endpoints |
| `webapp/bot_roulette_web/settings.py` | The model, where it runs (OpenRouter or `LLM_BASE_URL`) and its key: read from `.env`, changed live by the ⚙ settings panel, which writes them back |
| `webapp/bot_roulette_web/chats.py` | Saved chat histories: one JSON per chat, atomic writes, id-addressed only |
| `webapp/bot_roulette_web/home.py` | The home folder: `.env`, `config.yaml`, `personas/`, `chats/` |
| `webapp/bot_roulette_web/static/index.html` | Web client (picker + chat UI) |

## Tests

```
pytest
```

from the repository root runs the library's tests (`tests/`) and both
apps' (`cli/tests/`, `webapp/tests/`). No test calls a real model: a
fake client stands in for it, and the checks with OpenRouter and with a
local server are faked too. GitHub runs them on every push to `main` and
every pull request, on Linux and Windows, with Python 3.10 and 3.13
([`tests.yml`](../.github/workflows/tests.yml)).
