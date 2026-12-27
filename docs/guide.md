# Guide

Setting up bot-roulette, creating personas, chatting with them and
measuring the result. [The method](method.md) explains what happens
underneath.

## Setup

Requires Python 3.10+. From the repository root:

```
pip install -r requirements.txt
```

That installs the library and both apps in editable mode, and pytest
for the [tests](library.md#tests). To use only
the library: `pip install .` (or `pip install ./cli`, `pip install
./webapp` for one app).

Both apps work in a **home folder** that holds `.env`, `config.yaml`,
`personas/` (and the `chats/` and `datasets/` they create): the folder
in `BOT_ROULETTE_HOME`, else the current directory. Run them from the
repository root and the home is the repository.

Create a `.env` file there:

```
OPENROUTER_API_KEY=sk-or-...
MODEL=deepseek/deepseek-v4.1-flash-1017
ACCESS_CODE=some-shared-secret     # optional: the web app asks for it first
GENERATION_ALLOWED=true            # allow creating personas from the web app
CANCELLATION_ALLOWED=true          # allow deleting personas from the web app
CHAT_MEMORY_ALLOWED=true           # save chats to disk and offer resume
IMAGE_MODEL=google/gemini-3.1-flash-image   # optional: a passport photo of each new persona
```

One model (from `.env`) is used for everything but the portraits; to
import CVs it must accept images, since it reads each page as one.
`MODEL` and its key can also be left out and set from the web app's
**⚙ settings** panel instead (see [Web app](#web-app)), which writes
them into `.env`. Values in `.env` take precedence over variables of
the same name already set in the OS environment.

`IMAGE_MODEL` is optional: with it, every new persona gets a portrait
(see [How a persona is built](method.md#how-a-persona-is-built)); any image model
on [OpenRouter](https://openrouter.ai/models?output_modalities=image)
works. It runs on OpenRouter, with `OPENROUTER_API_KEY`, even when the
chat model runs on your own server, unless it has a server of its own
(see [A local image model](#a-local-image-model)). The settings panel
doesn't show it: set it in `.env`.

Everything else that tunes the apps lives in `config.yaml`, with a
comment on each setting. Its `web:` section (chat limits, the judge, CV
upload size) is read by the web app only; `creation:`
(CV pages, interview length, voice calibration) and `random_personas:`
(the lists a random persona's background is drawn from: age bands,
education, areas of work...) are the library's settings, used by both
apps. The web app checks the file when it starts, the CLI before each
command that uses it (`cv`, `random`, `enrich`); both refuse to run
with an unknown, missing or invalid key, and the message names it.

### A local model, or any OpenAI-compatible server

Instead of OpenRouter, the model can run on any server with an
OpenAI-compatible API: on your own machine, or a hosted one. In the web
app, choose it in the ⚙ settings panel (“your own server”, then its
address): the panel suggests the models the server lists, and checks
the model against them before saving. Or point `.env` at it (the panel
writes the same lines, and the CLI reads them); `OPENROUTER_API_KEY` is
then not needed:

```
LLM_BASE_URL=http://localhost:11434/v1   # the server's address (here, Ollama's)
MODEL=qwen2.5vl:7b                       # the model, as the server names it
LLM_API_KEY=...                          # only if the server needs a key
```

| Server | `LLM_BASE_URL` |
|---|---|
| Ollama | `http://localhost:11434/v1` |
| LM Studio | `http://localhost:1234/v1` |
| llama.cpp (`llama-server`) | `http://localhost:8080/v1` |
| vLLM | `http://localhost:8000/v1` |

A key only goes to the server it was saved for: changing the address
drops your server's saved key, and the OpenRouter key, kept for when
you switch back, is never sent anywhere else. Worth knowing:

- **Images.** Importing a CV needs a model that accepts images (a
  vision model, such as Qwen2.5-VL or Gemma 3); everything else works
  with any chat model.
- **Context length.** A persona's prompt, a long chat and the
  interview need far more than the few thousand tokens some servers
  give a model by default, and Ollama silently cuts the start of a
  prompt that doesn't fit: here, the persona itself. Give the model at
  least 32k tokens: `OLLAMA_CONTEXT_LENGTH=32768` for Ollama, the
  context length in LM Studio's load settings, `-c 32768` for
  llama.cpp, `--max-model-len 32768` for vLLM.
- **Reasoning models** think before every reply and every judge
  verdict, which is slow on a home GPU. The judge and the CV steps
  can't switch that off per request here, as they do on OpenRouter:
  switch it off in the server's settings, or pick a model that doesn't
  think. A trace left in an answer (`<think>…</think>`) is dropped.
- **JSON answers** (the judge's verdicts, the evaluation rubric) are
  asked for with a JSON schema, which all four servers above accept. A
  server that refuses it, such as DeepSeek's own API, is asked in the
  older JSON mode instead, or else by the prompt alone.
- **Smaller models** break the reply format more often (each break
  costs a retry) and make a weaker judge, which lets a reply through
  when it can't decide.
- **Ports.** The web app and vLLM both default to port 8000: start one
  of them on another (`bot-roulette-web --port 8001`).

### A local image model

The portraits can also come from your own image server, on your machine
or a hosted one, if it follows OpenAI's image API (`POST
/v1/images/generations`), as LocalAI and stable-diffusion.cpp's
`sd-server` do. Point `.env` at it; portraits then need no
`OPENROUTER_API_KEY`:

```
IMAGE_BASE_URL=http://127.0.0.1:8888/v1   # the server's address (here, sd-server --listen-port 8888)
IMAGE_MODEL=z-image-turbo                 # the model, as the server names it
IMAGE_API_KEY=...                         # only if the server needs a key
```

The image server gets `IMAGE_API_KEY`, never the OpenRouter key. Worth
knowing:

- **Size.** A portrait is asked for at 768×1024 pixels (3:4), about the
  megapixel most open image models are made for.
- **The model.** The portrait prompt is a paragraph of plain prose that
  also says what to avoid ("no retouching"). Models that read prompts
  with a language model follow it best (Z-Image Turbo, FLUX.2 [klein],
  FLUX.1 [schnell], Qwen-Image); older Stable Diffusion models (1.5,
  SDXL), made for short lists of keywords, follow it loosely.
- **Time.** The apps wait up to 10 minutes for an image: a server may
  load the model first, or draw on a CPU. Stopping a creation job takes
  effect once the image is back.

## Creating a persona

Two entry points, one shared development pipeline (described in [How a
persona is built](method.md#how-a-persona-is-built)):

```
# from a real CV
bot-roulette cv --pdf resume.pdf --max-turns 40

# invented from scratch: you say who they are, the background is random
bot-roulette random --first-name Anna --surname Rossi --sex female --country Italy
bot-roulette random --first-name Kenji --surname Sato --sex male --country Japan --chat-language English
bot-roulette random --first-name Anna --surname Rossi --sex female --country Italy --seed 42   # reproducible background
```

A CV can have at most `cv_max_pages` pages (20, in `config.yaml`): each
one is a model call, so a book picked by mistake would cost hundreds.
No CV at hand? `python example.py`, from the repository root, writes a
fictional one to try: `maya_chen_cv.pdf` (it needs `pip install
reportlab`).

New personas are written into the home folder's `personas/`: first the
root v0.1 folder, then the enriched `<name>_<timestamp>/` folder you
chat with. You never chat with the v0.1 root; it is kept only as the
lineage parent, with the interview transcript. `--max-turns` overrides
the interview length (`interview_questions` in `config.yaml`).

The web app offers a persona for chatting once it is `chat_ready: true`
in the YAML: when `HOW YOU TEXT` has been rewritten from stranger chats
(`voice_calibrated: true`), or right away for the first persona in an
empty `personas/` folder, which has nobody to text and keeps its
interview `HOW YOU TEXT`. Once a second persona exists, you can
calibrate the first one too (this runs voice calibration only; the same
command retries a calibration that failed or was stopped):

```
bot-roulette enrich personas/giulia_<timestamp>/giulia.yaml
```

To re-run enrichment from saved field notes (no new interview), against
the v0.1 parent so a compressed core is not the input:

```
bot-roulette enrich personas/giulia_<timestamp>/giulia.yaml --rebuild
```

If a run dies or is stopped before the persona is enriched, finish it
with `bot-roulette enrich personas/<root>/<name>.yaml` on the v0.1
root (the log of the failed run prints the exact command). It doesn't
start over: the interview is saved after every answer, so one that was
cut short goes on from the next question, up to `interview_questions` (a
`--max-turns` given to the first run isn't remembered). It refuses a
root that was already developed. In the web app, “finish creating them”
goes on in the same way (see [Web app](#web-app)).

## Chatting

### Web app

```
bot-roulette-web                 # --host / --port / --reload as needed
uvicorn bot_roulette_web.server:app --reload    # the same, with uvicorn directly
```

Then open http://localhost:8000 (if `.env` sets an `ACCESS_CODE`, the
browser asks for it first). The app opens on a **persona picker**:
every enriched persona is listed with its name, and so is one whose
creation stopped halfway, marked “unfinished” (if `.env` lets the web
app create or delete personas); selecting one shows its
portrait, if it has one, and the full core description as a preview. “chat with this person” is enabled
once the persona is chat-ready (see [Creating a
persona](#creating-a-persona)). From the picker you can also:

- **Generate a new persona** — you give the first name, surname, sex and
  country (and, optionally, a language they must be able to chat in);
  the background is random, though you can fix any of its traits for
  this generation (the choices are not saved): pick a value from its
  list, or “✎ write your own…” to put it in your own words (an exact
  age, a named town, a precise job). It then runs the full
  development pipeline (looks → interview → enrichment → voice, and a
  portrait with `IMAGE_MODEL`) in the background.
  Takes several minutes; the status bar tracks it, and “✕ stop” aborts it
  after the current step. Whatever it already saved stays in the list.
- **Import from CV** — upload a PDF résumé, scanned or not (the model
  must accept images); same pipeline, seeded from the CV instead. The
  PDF itself isn't kept.
- **Finish creating them** — for a persona that can't chat yet, because
  its creation failed or was stopped: it goes on from where it got to,
  in the middle of the interview or with the voice calibration alone.
  “delete” removes what was saved instead.
- **Watch two personas chat** — spectator mode: pick two personas and
  they text each other while you watch. By default the show pauses after
  each turn so you can edit it before it reaches the other one; switch
  to “▶ auto” to let it run uninterrupted.
- **Watch them use an AI assistant** — write a task for the selected
  persona (“write a cover letter for a job at a nursery school”) and
  watch them get it done with an AI assistant (see
  [Scenarios](method.md#scenarios)). The persona's messages, and the thoughts
  behind them, are on the right, the assistant's answers on the left.
  The show runs on its own until the persona closes the app, the limit
  in `config.yaml` is reached, or you stop watching.
- **⚙ settings** (top right) — see and change where the model runs
  (OpenRouter, or your own OpenAI-compatible server: see [A local
  model](#a-local-model-or-any-openai-compatible-server)), the model and
  its API key. Each change is checked first, with OpenRouter or the
  server, at no token cost: an unknown model, a rejected key or an
  unreachable server is refused and nothing is saved. Then it is written
  to `.env` and applied at once: the next reply in every open chat, and
  a persona being created, use it. Keys are never sent back to the
  browser, only their last 4 characters. Anyone who can open the web app
  can change all of these, and so decide where chats and CVs are sent;
  until the model (and, on OpenRouter, the key) is set, chats and
  persona creation are refused.

**Access code.** With `ACCESS_CODE` set in `.env`, every page asks for
it: the browser shows its own sign-in popup (type the code as the
password; the username is ignored) and then sends it by itself until
the browser is closed. Without it, nothing is asked, and anyone who can
reach the app can chat, use the ⚙ settings panel and, when `.env`
enables them, create and delete personas. The app listens on 127.0.0.1
(this machine only) by default; before exposing it to a network, set an
access code and serve the app over HTTPS, since the browser sends the
code with every request. Restart the app after changing the code.

With or without a code, the app refuses requests that other websites'
pages make through your browser. It compares the address the page came
from with the one the request was sent to, so a reverse proxy in front
of the app must pass on the browser's `Host` header, as it is or as
`X-Forwarded-Host` (in nginx, `proxy_set_header Host $http_host;`).

During a chat, “who is this?” reveals the persona's portrait, core and
scenario (the chat itself shows no photo: in the scenario, the app has
none), and “change persona” returns to the picker.

Under the persona's latest reply, “✎ edit” lets you rewrite it —
bubbles, state and thoughts — and “↻ regenerate” replaces it with a
fresh reply to the same message (as many times as you like; it doesn't
count toward the message limit). Both work until you send your next
message; from then on the persona remembers the reply you kept as what
it said and felt. If the model fails to answer, the persona never got
your message: it goes back into the box, to be sent again.

**Saved chats.** One WebSocket connection is one session. With
`CHAT_MEMORY_ALLOWED=true` each chat is saved at every turn, before the
reply is even shown (closing the page while the persona is typing loses
nothing), and after every edit or regeneration, to the home folder's
`chats/<persona>/<chat_id>.json` (together with its entry story, so a
resumed chat continues the same scene) and can be resumed later from the
picker; with the flag off, no chat file is ever written and state dies
with the connection. Deleting a persona also deletes its saved chats; a
chat deleted while it is open ends at your next message.

### CLI

```
bot-roulette chat personas/giulia_<timestamp>/giulia.yaml
bot-roulette chat personas/giulia_<timestamp>/giulia.yaml --debug   # also show <state>/<thoughts>
bot-roulette chat personas/giulia_<timestamp>/giulia.yaml --no-judge

# watch the persona use an AI assistant to get a task done
bot-roulette assist personas/giulia_<timestamp>/giulia.yaml --task "write a cover letter for a job at a nursery school"
bot-roulette assist personas/giulia_<timestamp>/giulia.yaml --task "..." --debug   # also show the task story, <state>/<thoughts>
```

If the model fails to answer in a chat, press Enter to send the same
message again. `bot-roulette --help` lists every command; `python -m
bot_roulette_cli` works too, when the `Scripts` folder of your Python
isn't on the `PATH`.

## Datasets and evaluation

The personas can also be made to text *each other* offline, in batch, to
get a sample of conversations you can measure instead of eyeballing.
What a dataset holds and how it is scored is described in [How the
result is measured](method.md#how-the-result-is-measured).

```
bot-roulette dataset                                  # every pair, 1 conversation each
bot-roulette dataset --repeats 3 --turns 24           # 3 conversations per pair
bot-roulette dataset --personas sara_2026... rosa_2026...
bot-roulette evaluate datasets/20260726_120000
bot-roulette evaluate datasets/20260726_120000 --no-rubric   # metrics only, no LLM
```

`bot-roulette dataset` writes one JSON per conversation, plus a
`manifest.json`, into the home folder's `datasets/<timestamp>/` (or
`--out`, a folder that doesn't hold a dataset yet). Files are flushed as
they finish, so an interrupted run still leaves a usable dataset. Two
versions of the same person (a persona and its rebuild) are never paired.

`bot-roulette evaluate` writes `report.md` and `evaluation.json` into the
same folder; both say which model wrote the conversations and which one
scored them. Each score is saved as it comes, in
`unfinished_evaluation.json`: if you stop it, or some scores fail, run it
again with the same model and it asks only for the missing ones (delete
that file to start over). `--no-rubric` keeps the scores already there.
