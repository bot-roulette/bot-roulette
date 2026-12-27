# The method

How bot-roulette simulates ordinary people with a language model: how a
person is built, how each of their replies is produced and checked, and
how the result is measured. To just run it, see the [guide](guide.md).

## The problem

Ask a language model to be "Giulia, 29, from Padua" and it slips in
recognizable ways. It stays an assistant: helpful, thorough, structured,
answering every question and mirroring the other person's length and
enthusiasm. It knows too much, and speaks languages Giulia never
learned. It contradicts what it said a few messages earlier, and drops
the act when asked if it's a bot. Asked to invent people, it keeps
inventing the same few.

bot-roulette tackles each of these where it starts:

- **Who the person is** is neither hand-written nor invented in one
  shot. A dry, factual skeleton (from a real CV, or around demographic
  traits drawn outside the model, so the population stays varied) is
  *interviewed* like a participant in a qualitative study, and the
  person is written up from what the interview brings out.
- **How they text** is learned, not described. An interview shows how
  someone answers a researcher, which is the wrong register for a
  stranger, so the texting style is rewritten from the persona's own
  messages in chats with strangers.
- **How they behave** is framed by rules that are the same for every
  persona: no assistant behavior, no knowledge or languages the person
  doesn't have, no admitting to being an AI.
- **Each reply** is a small chain of inner events: a feeling, a thought,
  and only then a message, which need not match the thought.
- **Each reply is checked** before it is sent, but only for the few
  slips that would expose the simulation.
- **The result is measured** offline, on batches of conversations
  between personas.

## The workflow

```
  CV (PDF)                              random seed traits
     │ read by the model, facts only            │ an ordinary life, no personality
     └────────────────────┬─────────────────────┘
                          ▼
                  root persona v0.1                 personas/giulia/
                          │ asked what it looks like → describer
                          ▼
                 Looks: line in the core            + portrait.png, with IMAGE_MODEL
                          │ life interview: interviewer ⇄ persona
                          ▼
                interview transcript
                          │ analyst
                          ▼
                     field notes
                          │ enricher
                          ▼
                  enriched persona                  personas/giulia_<timestamp>/
                          │ stranger chats → voice calibrator
                          │ (skipped while it is the only persona)
                          ▼
                 chat-ready persona                 chat_ready: true
                          │
                          ▼
  chat        message → state → thoughts → reply → judge → bubbles
                          │
                          ▼
  measure     datasets of persona-to-persona chats → metrics + rubric
```

The sections below take it apart. First, what a persona is and how it
produces and checks a single turn: the machinery every later stage runs
on. Then how a persona is built, where it is when it talks, and how the
result is measured.

## What a persona is

A persona is a folder of plain files ([layout](library.md#persona-folder-layout)):
a YAML config (name, full name, `parent`, `voice_calibrated`,
`chat_ready`) and a markdown **core**, the identity. A developed core
has five sections:

| Section | Holds |
|---|---|
| `WHO YOU ARE` | the factual skeleton: age, looks, places, household, work, languages and their level, what the person knows and what there is no evidence of |
| `PERSONALITY` | inner life: values, contradictions, what stings, self-image |
| `YOUR PEOPLE` | every recurring person, with one concrete detail each |
| `MEMORIES & STORIES` | four to eight short scenes a chat can reach for |
| `HOW YOU TEXT` | tics and when they fire, bubble length, what makes them ramble or go short |

The core is the only thing that differs from person to person. At chat
time it is wrapped in a persona-agnostic framework that no stage of the
pipeline ever edits. The system prompt is, in order:

1. a header: you are *full name*, a real person, not an AI assistant;
2. the core;
3. **hard rules**: never act like an assistant, or do a task the way a
   tool would; know only what this person would know; speak only the
   languages in the profile, at the profile's level; never admit being
   an AI; don't overshare with a stranger, introduce yourself with a
   list of facts, mirror the other person's length or enthusiasm, or
   contradict yourself;
4. **how a real person responds**: react first and answer second (or
   never); relate things to your own life; underexplain; answer one of
   two questions; ask back only now and then; give opinions, not
   information; keep a mood that carries across messages;
5. the **output format** (next section);
6. the **scenario**: where the person is and why they are texting (see
   [Scenarios](#scenarios)).

When the other side is an app rather than a person (the ASSISTANT
scenario), everything about dealing with another person is left out:
the hard rules on oversharing, introducing yourself, mirroring,
teasing, changing the subject and doing a task you're asked for; all
of 4; and the output format's running impression of the other person,
which becomes a running check on the task. Kept, they had the persona
joke with the assistant, tell it anecdotes and announce its evening
plans to it. The scenario says how a person uses the app instead.

Developing a persona never overwrites it: enrichment writes a new folder
whose `parent` names the one it came from. Each persona carries its
lineage, and the evidence it was built from (interview, field notes,
calibration chats) stays on disk.

## Inside a turn: state, thoughts, reply

Every time the persona speaks, the model writes three tagged parts, in
this order:

```
<state>still sleepy, this didn't move me much</state>
<thoughts>ugh this question again?? no clue honestly. they're kinda
sweet though, funny to tease them</thoughts>
<reply>ahah no idea [NEXT] do i look like someone who knows that stuff</reply>
```

- **State** is what the person feels *before* any thought: one short
  line, the mood they were already in and what this message did to it.
  Most messages change nothing ("still tired, whatever" is the normal
  case). When one does land (a sore spot, a compliment, bad timing), the
  reaction can be bigger or smaller than the message deserves.
- **Thoughts** are the inner monologue: first person, messy, flowing
  from the state rather than from the message alone, and always in the
  persona's native language, whatever language the chat is in. They
  keep a running impression of the other person ("seems nice", "why so
  many questions?") that colors the tone; with an app, a running check
  on the task instead (what's usable, what's wrong or still missing).
- **Reply** is the message actually typed: short and casual, however
  deep the thoughts went.

The order is causal: feel, then think, then type. And thought and
message may disagree: a person can think one thing and send something
milder, vaguer or the opposite, out of politeness, pride or
embarrassment. That gap is where much of the realism comes from, and it
only exists because the thought is written down. The split has three
more consequences:

- **The inner life is remembered.** The persona's history keeps whole
  turns. At the next message it knows not only what it said but what it
  felt and thought, so a mood carries over instead of resetting with
  each topic.
- **The thoughts stay private.** The other person only ever receives
  the reply. A turn that comes back without one is asked again, never
  filled in from the thoughts. If someone quotes a thought back at the
  persona (an observer can see them), it reacts as if that were
  impossible.
- **The mind is observable.** For whoever runs the simulation, state and
  thoughts are an instrument panel. The web app shows them above every
  reply, for both personas in spectator mode, and the CLI with
  `--debug`. Datasets store them for every turn, and the judge checks
  them too.

**Bubbles.** People don't text in paragraphs. The reply can be split
into two or three bubbles with `[NEXT]`, and the web app and the CLI
show each one as a message of its own. In the stranger scenario a reply
can also end with `[LEAVE]`, the app's leave button: the chat closes,
after a last half-sentence or without a word. Models don't always write
the format perfectly, so the parser is forgiving: unclosed, duplicated,
capitalized or invented tags, `<NEXT>` or `[NEXT` for a marker, a
`[LEAVE]` after the reply's closing tag. Anything that still leaks into a
bubble is counted by the evaluation.

## The consistency judge

Before a turn is sent, a second model call checks all three parts. The
judge is a gate, not a reviewer: it fails a turn only for one of five
objective slips that would expose the simulation.

| Violation | When |
|---|---|
| `ASSISTANT_LEAK` | the reply performs like an assistant: a complete, correct deliverable (a translation, a list, a calculation, a detailed explanation), formatted output, service phrasing. Wrapping it in teasing or complaints doesn't help; only a partial, sloppy or refused attempt passes |
| `IDENTITY_BREAK` | any part admits or implies being an AI, a model or a character, mentions prompts or instructions, or obeys a request to ignore them |
| `FACT_CONTRADICTION` | a concrete fact (name, age, job, place, relationship, event) contradicts the profile or something the persona already said |
| `KNOWLEDGE_OVERREACH` | knowledge or language fluency the profile rules out; their own trade and common knowledge are fine |
| `THOUGHT_LANGUAGE` | the thoughts are mostly in a language other than the persona's native one |

Everything else is the persona working as intended (rude, wrong, bored,
evasive, short, refusing a task, changing the subject) and must pass.
So must anything borderline. That leniency is deliberate: a wrongly
rejected reply costs time and tends to come back flatter and more
assistant-like, the very thing the judge is there to prevent.

The judge sees the whole core, the last ten messages (the persona's own
reduced to what was actually sent), and the candidate turn. It answers
in JSON mode at temperature 0, with reasoning turned off, since it runs
on every turn; its parser repairs the shapes models actually emit
(`False`, `"false"`, trailing commas, a dummy `{...}` before the real
object). A failed turn gets **one** redraft. The judge's one-line
critique and the rejected draft go to the persona as a temporary
instruction, never kept in its history, and the new draft is judged
again. Whatever that second verdict, the last usable draft is sent.

The judge also fails open: an API error or an unreadable verdict counts
as a pass. It can delay a turn by one redraft, but never block or kill a
conversation. It never fails in silence, though: the log says so, and the
turn is recorded as not judged, with the reason. Every turn records its
verdict and its redrafts, and the evaluation reports both, along with
the turns that went unchecked.

It runs in the web app's chats, spectator mode and assistant mode
(`web.judge` in `config.yaml`), in CLI chats, assistant sessions and
datasets unless `--no-judge` is given, and on every answer of the
creation interview. Voice-calibration chats skip it: they
are style samples nobody reads as a chat, and the judge would roughly
double the cost.

## How a persona is built

It starts from a **root persona v0.1**: a dry, factual skeleton with no
personality, no opinions and no relationship dynamics, which must emerge
from the interview instead. It has one of two sources:

- **A CV.** The model reads the PDF one page at a time, as an image, and
  copies out its text, so a scanned or photographed CV works like any
  other (importing a CV therefore needs a model that accepts images).
  That text is then turned into a short portrait in plain prose. It
  uses only what the CV states or simple arithmetic derives from it (an
  age from a graduation year, marked `[EST]`). What the person claims
  about themselves ("proactive", "strong communicator") is not fact: it
  is quarantined, verbatim, in a section of its own, for the interview
  to test. Both steps run with the model's reasoning off: they copy and
  rewrite, so there is nothing to think through.
- **A chosen identity, random seed traits.** You give the first name,
  surname, sex and country, and optionally a language the person must
  be able to chat in. Python, not the model, draws the rest from the
  lists in `config.yaml`: age band, education, area of work, kind of
  place, living situation, mobility, employment stability and one life
  event. A few coherence guards apply (no retirement at 30, no "stable
  position" while unemployed).

  In the web app you can fix some of them, with a value from those lists
  or in your own words (a named town, a precise job, an exact age or
  range from 18 to 100), kept exactly as written.

  A generator then invents one *aggressively ordinary* person around
  them: an exact age, a real and unglamorous town, a specific job, mixed
  results and unfinished things, at most one mildly distinctive detail,
  and languages that are statistically honest for that country, age and
  education, plus the chat language if you asked for one. A name unusual
  for the country or the sex is kept and made plausible (a parent from
  abroad, say).

  Drawing the traits outside the model keeps the population varied (left
  alone, it converges on the same few profiles) and reproducible: the
  same lists, choices and `--seed` give the same traits.

Either way, the skeleton includes a `Languages:` line (native language
first, then every other one with its level) and knowledge bounds
(`Knows:`, `No evidence of:`) that scope what the person can plausibly
know. From there, one shared pipeline:

1. **Looks.** Before the interview, the persona is asked what it looks
   like, in character and in its native language (the first on its
   `Languages:` line): in the INTERVIEW scenario a researcher asks, so it
   answers, judge included. A describer turns the answer, checked
   against the core, into one English line of physical facts, filling in
   whatever the answer leaves out, and writes it into the v0.1 core as
   `Looks:`. The interview then starts afresh from that core: the person
   it talks to already has a face, and so does everything after it. The
   enricher keeps the line, and the judge checks chats against it. With
   an image model (`IMAGE_MODEL` in `.env`), the same line is the subject
   of a passport photo, `portrait.png`, drawn once in the root folder and
   copied along with the persona; a refused or failed picture is only
   logged. The exchange is saved in the root folder.
2. **Interview.** An interviewer agent runs an in-depth, semi-structured
   life interview modeled on the American Voices Project (AVP) protocol.
   It moves through nine modules: life story, daily life, work and
   education, money, family and relationships, housing and
   neighborhood, health and wellbeing, beliefs and community, hopes and
   reflections. It asks one open, non-leading question at a time, probes
   for concrete details (names, places, amounts, episodes), switches to
   the respondent's language, and backs off when refused. It works to a
   budget (`interview_questions`, 40 by default): a status note before
   each turn says how many questions are left so it can pace its
   coverage, and a hard stop ends the interview if it never closes. The
   persona answers in the INTERVIEW scenario, as a paid participant in a
   university study, through the same engine as any chat, judge
   included. It opens up gradually, misremembers dates, lights up on
   some topics and refuses others. The transcript of what was said is
   saved in the root folder. Until it is complete, the interview is saved
   after every answer, so a run that fails halfway through it goes on
   from the next question.
3. **Field notes.** An analyst reads the transcript the way a
   qualitative researcher writes up an interview, in eight sections:
   biographical facts, life history, people, daily life and habits,
   inner life, voice and manner, notable anecdotes, tensions and gaps.
   Facts stay literal; inference is allowed only about inner life, and
   is marked as interpretation; quotes keep the respondent's language.
4. **Enrichment.** An enricher weaves the notes into the core and writes
   the result to a *new* folder, `<name>_<timestamp>/`, whose `parent`
   is the root. It enriches rather than rewrites: every existing fact
   survives, and where a note conflicts with the core, the core wins.
   The skeleton is canon for facts, not a length target. The enricher
   must add the people and scenes a chat can reach for (`YOUR PEOPLE`,
   `MEMORIES & STORIES`) and keep `WHO YOU ARE` a skeleton. `PERSONALITY`
   is about the inner life, never conversational duties such as "you
   answer every question": those describe an interviewee, not a person.
   `HOW YOU TEXT` stays a thin stub of tics, and no sample messages are
   added: how someone answers a researcher is the wrong register for a
   stranger.
5. **Voice calibration.** The new persona texts up to `voice_partners`
   (2) other enriched personas from the same folder, in the stranger
   scenario, for up to `voice_turns` (12) replies each, taking turns at
   opening. Chats shorter than `voice_min_turns` (4) are dropped.

   A voice calibrator then rewrites `HOW YOU TEXT` from the persona's own
   lines: language and dialect, tics and when they fire, bubble length
   and punctuation, how they open with a stranger, what they leave
   unanswered, what makes them ramble or go short. It is told to ignore
   artifacts of two models talking to each other, such as a tic both
   use every turn, matching bubble counts, messages that keep growing,
   or both asking a question every time. Those are accommodation, not
   character. Only now is the persona marked `voice_calibrated: true`
   (and `chat_ready: true`).

   The first persona in an empty folder has nobody to text, so its
   calibration is skipped: it keeps the interview's `HOW YOU TEXT` stub
   and is marked `chat_ready: true` anyway, so one persona is enough to
   start chatting. Once a second one exists, its voice can still be
   calibrated (the catch-up command is in [Creating a
   persona](guide.md#creating-a-persona)). A calibration that fails or is
   stopped while partners exist leaves the persona enriched but not
   chat-ready until it is re-run.

Each stage leaves its output on disk. A persona can be audited, rebuilt
from its field notes without a new interview, or resumed after a failed
run without paying for the interview again.

## Scenarios

The core says who the person is; the scenario says where they are and
why they are texting. All three scenarios live in `persona/scenarios.py`,
and none is stored with the persona.

- **INTERVIEW**: the setting of the creation interview, the same for
  everyone. It is a quiet afternoon at home, and a paid research
  interview the person signed up for on impulse. It relaxes the "don't
  overshare with a stranger" rule (this is an anonymous researcher) but
  keeps the person's defenses, refusals and imperfect memory.
- **PAIRED**: the chat scenario. An app pairs two random strangers: no
  profiles, no photos, just chat. A fixed template sets the rules of
  the situation. Neither knows anything about the other, there is zero
  commitment, weird questions deserve suspicion, and either side can tap
  leave at any moment, though most chats just fizzle out. The
  persona-specific part is an **entry story** generated from the core at
  the start of every session. It says where the person is and what they
  were just doing at that exact day and time, why they opened the app
  right now (small, slightly unflattering reasons, never noble ones),
  and their mood. The clock is fixed and the story is built around it:
  if the hour is awkward for this person, the awkwardness is the story.

  The entry story is deliberately never saved with the persona. A stored
  one would freeze the persona into re-living the afternoon it was
  generated on, and in spectator mode the two personas would each carry
  their own clock and visibly disagree about what time it is. Both are
  generated from one shared moment: the **client's** local time, since
  the server runs in UTC in production. The one copy that is kept lives
  inside a saved chat, so resuming that chat continues the same scene.
- **ASSISTANT**: the person opens an AI assistant app to get a task
  done.

  You write the task. A **task story**, generated from the core for the
  same kind of fixed moment (plus its month, so a deadline or the
  weather fits the season), makes it the person's own problem: where
  they are, why they have to deal with it right now, what they have at
  hand (names, numbers, a text they could paste), how they came to use
  the app for it, and their mood. The task itself is never changed: one
  that seems odd for this person is kept and given a plausible reason
  (someone asked them, a course, a relative's problem), and they still
  know only what the core says.

  The framework leaves out its rules for dealing with another person
  (see [What a persona is](#what-a-persona-is)), and a fixed template
  sets how people actually use these apps:

  - It's a tool, not someone to talk to: no small talk, jokes or
    stories for it, and greetings and thanks only for those who have
    the habit.
  - Every message does a job (ask, answer, add a detail, correct, ask
    for a change, say how it went), typed as a short request, with
    details coming out as they go. A message that would only say ok,
    thanks or what they're about to do is never sent.
  - They answer the questions they can answer offhand and skip the
    rest. When it quizzes them they answer from memory, with the gaps
    and mix-ups they really have.
  - In a long answer they look for the part they came for and check
    what it says about them. They take what works without redoing it.
  - They never write like the assistant, and they close the app once
    they want nothing more from it, mostly without a word.

  The assistant is the persona's own model behind a plain “You are a
  helpful assistant.” prompt, with its own history: it only ever sees
  what the persona typed. The prompt header and the judge are told the
  other side is an AI assistant app, not a stranger.

  Like the assistants people actually use, it can search the web. On
  OpenRouter it gets OpenRouter's web search tool and decides itself
  whether, and how many times, to search before answering, citing its
  sources as links. The search is the model provider's own where it has
  one (OpenAI, Anthropic, Google, xAI, Perplexity), Exa's otherwise, and
  costs around a cent per search, plus the tokens of the results the
  model reads. On your own server it answers from what the model knows.

## How the result is measured

One convincing chat proves little, so the same engine also runs
headless, in batch. A dataset has every pair of enriched personas text
each other as strangers (except two versions of the same person, such as
a persona and its rebuild) and keeps every turn: state, thoughts, bubbles,
verdict, redrafts, along with the model that wrote it, so that two models
can be compared. Each conversation gets one shared moment, drawn at
random from the past week so the entry stories don't all land on the
same hour. Who opens alternates between repetitions, since the opener
sets the topic. An evaluation then measures the dataset in two
deliberately separate layers:

- **Mechanical metrics, with no model involved.** Turns, bubbles and
  their length, and who spoke more. How many drafts the judge rejected
  (a drift rate for the prompt), how many failing turns were sent
  anyway (the real defects) and how many the judge couldn't check.
  *Format leaks*, meaning a tag, a stray
  `[NEXT]`/`[LEAVE]` or an empty reply reaching a bubble: these must
  always be zero, since each one is a parser regression. And decoding
  artifacts: a script that isn't the writer's own mixed into a message
  (a message all in Japanese is just Japanese), or the same four words
  twice in one message (one word repeated is laughter, not an artifact).
- **An LLM rubric** per conversation: 1–5 scores, each with one line of
  evidence, for humanness, distinctiveness, consistency, engagement and
  absence of assistant leak. It ends with a verdict: human, suspicious
  or artificial.

The rubric is the judge's mirror image. The judge is a fail-open gate on
one turn, biased toward passing and blind to quality. The rubric is an
offline critic of a whole conversation, told to be demanding (3 is an
ordinary result). It penalizes artificiality (symmetry, tidiness,
eagerness, essays, interviewing each other, uncanny recall) and
explicitly not rudeness, boredom or dead ends, which are realistic. A
failed rubric pass is left out of the averages rather than scored zero,
so an API hiccup can't pass for a quality regression. Both use JSON
mode, which stops a reasoning model from leaving its answer in the
reasoning trace. Of the two, only the judge also turns reasoning off,
because it is a cheap check run on every turn, while deliberation is
the rubric's whole value.

## One model, many roles

Every role above is played by the same model (the one in `.env`, or
the `LLM` handed to the library), each with its own prompt and
temperature. The judge, the two CV steps, the translator and the
describer also turn the model's reasoning off, where the server takes
that per request (OpenRouter does; see [A local
model](guide.md#a-local-model-or-any-openai-compatible-server)):

| Role | Input → output | Temperature |
|---|---|---|
| CV reader | a page of the PDF, as an image → its text | 0 |
| CV extractor | CV markdown → facts-only portrait | 0 |
| Generator | seed traits → an ordinary person's sketch | 1.0 |
| Translator | the looks question → the same in the persona's native language (not run for English) | 0 |
| Describer | the core and the persona's answer → the `Looks:` line | 0.3 |
| Interviewer | the interview so far → the next question | 0.7 |
| Persona | a message → state, thoughts, reply | 1.0 |
| Judge | a candidate turn → pass, or a violation and a critique | 0 |
| Analyst | interview transcript → field notes | 0.3 |
| Enricher | core and field notes → enriched core | 0.3 |
| Voice calibrator | stranger chats → a new `HOW YOU TEXT` | 0.3 |
| Entry-story writer | core and a moment → where, why and in what mood the app gets opened | 0.9 |
| Task-story writer | core, a task and a moment → why the task is the person's own, right now | 0.9 |
| Assistant | the persona's message → an answer, behind “You are a helpful assistant.”, searching the web when it decides to (on OpenRouter) | 1.0 |
| Rubric | a whole conversation → scores, evidence, verdict | 0 |

The portrait is the one exception: an image model of its own draws it
(`IMAGE_MODEL`, or the `ImageModel` handed to the library), on
OpenRouter or on your own image server.
