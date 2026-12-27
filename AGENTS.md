bot-roulette simulates ordinary people with a language model. `docs/method.md`
explains the method and `docs/library.md` maps the modules: read the section
about what you're changing, not the whole file. Most modules start with a
docstring that says why they work the way they do: read it before you change
the file.

## Commands

Run everything from the repository root. The code must run on Python 3.10.

- `pip install -r requirements.txt` installs the library, both apps and pytest.
- `pytest` runs every test against a fake model: no key, no network
  (GitHub runs it too, on Python 3.10 and 3.13). Run
  `webapp/tests/test_web.py` as a whole file: its tests build on each other, so
  one picked out with `::` can fail.
- There is no formatter. Don't reformat lines you aren't changing.

## Prompts

The prompts decide how the personas behave, and the tests can't judge them: a
green `pytest` says nothing about a prompt change.

- Change a prompt only when the task is about how the model behaves. Never
  reword or shorten one in passing.
- Prompts, code and saved personas share exact strings: the `<state>`,
  `<thoughts>` and `<reply>` tags, `[NEXT]` and `[LEAVE]`, the `=== ... ===`
  section headers, the `Languages:` and `Looks:` lines,
  `NAME: ... | FULL_NAME: ...`, and some values in `config.yaml`. Search the
  whole repository before you change one.
- The model copies examples word for word. Describe the behavior you want
  instead of adding a sample line.
- `src/bot_roulette/chat/framework.py` builds the prompt of every scenario.
  When you change it, compare the output of `build_system_prompt` for
  INTERVIEW, PAIRED and ASSISTANT before and after, and show that the ones you
  didn't mean to change are identical.
- When you finish, say that the change hasn't been tried on a real model, and
  suggest the smallest run that would check it.

## Code

- Tests enforce the structure: which area of the library may import which, what
  the apps may use, and that the library never reads the environment. If one
  fails, move the code; don't loosen the test. Some search the source as text:
  in `src/`, even a comment that says `os.environ` or `fastapi` fails.
- Comments say why, often naming the bug that led to the code. Keep them when
  you refactor, and write new ones the same way.
- The chat protocol is in `webapp/bot_roulette_web/server.py`, both in its
  docstring and its handlers, and in `static/index.html`: change them together.
  No test runs the page, so try it in a browser.
- Ask before adding a dependency. The project is also offered under a
  commercial license, so GPL and AGPL packages, like PyMuPDF, are out.

## Documentation

The code, `README.md`, `docs/` and this file must always agree, and no test
checks that they do. The docs repeat many values from the code, such as
temperatures and limits.

- When you change something they describe, such as a command, a setting, a
  default, a behavior or a file name, update them in the same change.
- Before you finish, search them for what you changed, and say which ones you
  updated or that none needed it.
- If they already disagree with the code, ask the user which one is right.
- `CLAUDE.md` and `GEMINI.md` only import this file, so never edit them.

## Money, keys and personal data

- `.env` holds real API keys: don't read, print or commit it.
- Every `bot-roulette` command except `evaluate --no-rubric` calls the model
  set in `.env`, usually a paid one, and so do chats and persona creation in
  the web app. One new persona takes over a hundred calls. Before you run any
  of them, agree on a budget with the user; afterwards, report what it cost.
- A persona made from a CV is personal data. Add files to a commit by name,
  never with `git add -A`, and leave out new folders in `personas/` unless the
  user asks for them.

## Git

Stay on the branch that is checked out. Commit, push and create branches only
when the user asks.
