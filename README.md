# bot-roulette

Simulated people you can text with. A persona is built from a real CV or
invented from scratch, then interviewed about their life before you ever
chat with them.

Before typing, a persona feels something and thinks something. You can see
both; the person they're texting only gets the message:

```
feels    still sleepy, this didn't move me much
thinks   ugh this question again?? no clue honestly. they're kinda sweet
         though, funny to tease them
sends    ahah no idea
         do i look like someone who knows that stuff
```

The project is also a small, inspectable method for simulating ordinary
people with a language model. It's a research tool: before you let anyone
else chat with a persona, read [Intended use](#intended-use).

## How it works

Ask a language model to be "Giulia, 29, from Padua" and it stays an
assistant. It answers every question, knows too much, contradicts what it
said earlier, and drops the act when asked if it's a bot. bot-roulette
tackles each of these where it starts:

1. **A person starts as dry facts**, from a CV or around randomly drawn
   traits, with no personality yet.
2. **They are interviewed**, like a participant in a qualitative study.
   Their personality, people and memories are written up from what the
   interview brings out.
3. **They text other personas** as strangers, and how they write is
   learned from those chats, not described.
4. **Each reply is a feeling, a thought, and only then a message**, which
   need not match the thought.
5. **Each reply is checked** by a second model call, but only for the few
   slips that would expose the simulation.
6. **The result is measured** on batches of conversations between
   personas.

[The method](docs/method.md) explains each step and the reasons behind it.

## Quick start

You need Python 3.10 or later and an [OpenRouter](https://openrouter.ai)
key, or [your own model
server](docs/guide.md#a-local-model-or-any-openai-compatible-server).

```
git clone https://github.com/bot-roulette/bot-roulette
cd bot-roulette
pip install -r requirements.txt
```

Create a `.env` file in that folder:

```
OPENROUTER_API_KEY=sk-or-...
MODEL=deepseek/deepseek-v4.1-flash-1017
```

Create a persona. You say who they are and the background is random. It
takes several minutes and over a hundred model calls:

```
bot-roulette random --first-name Giulia --surname Marchetti --sex female --country Italy
```

When it's done, it prints the path of the new persona. Chat with her in
the terminal, where `--debug` shows what she feels and thinks:

```
bot-roulette chat personas/giulia_<timestamp>/giulia.yaml --debug
```

or start the web app, open http://localhost:8000 and pick her there:

```
bot-roulette-web
```

## What you can do

| | Terminal | Web app |
|---|---|---|
| Chat with a persona | `bot-roulette chat` | ✓ |
| Watch a persona use an AI assistant to get a task done | `bot-roulette assist` | ✓ |
| Watch two personas text each other | | ✓ |
| Create a persona from scratch | `bot-roulette random` | ✓ |
| Create a persona from a CV | `bot-roulette cv` | ✓ |
| Collect conversations between personas | `bot-roulette dataset` | |
| Measure them | `bot-roulette evaluate` | |

Creating personas in the web app is off until you set
`GENERATION_ALLOWED=true` in `.env`.

The [guide](docs/guide.md) covers all of this, the settings, and running
on a local model.

## Use it from Python

```python
from bot_roulette import LLM, Persona, live_paired_scenario, load_persona

llm = LLM.openrouter(api_key="sk-or-...", model="deepseek/deepseek-v4.1-flash-1017")
config = "personas/giulia_<timestamp>/giulia.yaml"

# Where she is right now, and why she opened the app.
scene = live_paired_scenario(llm, load_persona(config).core)
giulia = Persona(llm, config, scenario_text=scene)

answer = giulia("ciao! come va?")
print(answer.reply, answer.state, answer.thoughts, sep="\n")
```

The library ([`src/bot_roulette`](src/bot_roulette)), the command line
([`cli`](cli)) and the web app ([`webapp`](webapp)) are three separate
projects. [Library and code](docs/library.md) has the public API, the
layout of a persona folder, the modules and the tests.

## Intended use

bot-roulette was built for research: to study how well a language
model can simulate ordinary people, and how to measure it. Its personas
are made to pass for human (they never admit to being an AI), and one
can be built from a real person's CV. So, whatever you use it for:

- **Tell people they are talking to an AI.** Letting someone believe a
  persona is a real person deceives them, and in the EU the AI Act
  requires chatbots to say what they are (Article 50, applicable since
  2 August 2026). A study that keeps it hidden needs an ethics review
  and a debrief afterwards.
- **Build a persona from someone's CV only with their consent.** The
  persona, its interview and its chats are all personal data about that
  person, protected by privacy law (in the EU, the GDPR).
- **Don't use it to impersonate, deceive, defraud or harass anyone**,
  for instance with fake profiles on dating apps or social networks.

This section says how the project is meant to be used. It is not a
license term and doesn't change the license below.

## License

bot-roulette is available under two licenses:

- **[GNU AGPL v3](LICENSE)**, open source: anyone may use, study, change
  and share it, for any purpose. Whoever distributes it, or lets people
  use a modified version over a network (as a web service, say), must
  give them the complete source code of that version under the same
  license.
- **Commercial license**: to use it without the AGPL's obligations, for
  example in a closed-source product or service, contact Federico
  Ricciuti at ricciuti.federico@gmail.com.

Copyright © 2026 Federico Ricciuti.
