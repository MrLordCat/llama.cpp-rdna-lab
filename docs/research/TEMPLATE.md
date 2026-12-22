# Research note template

Copy the block below into `docs/research/experiments/<L><NNN>_<subject>.md`. The letter is the backend the
note studies, and the number is the next one of the shared counter (`AGENTS.md`, "Research note names").

Rules:

- **The Status block stays at the top and stays current.** Update it at the end of every session that touches
  the note. A reader who opens only the Status block should know whether the lane is alive, the best number,
  and what to do next. History goes into the sections below, not into the block.
- **Long notes.** When a note grows past ~50 KB, the Status block becomes the entry point. The dated sections
  below it are the record.
- **Results tables come from the run record, not from hand-copied numbers.** Use `python -I
  scripts/lab/lab.py report --lane L` or `runs`/`run-show <uid>`, or a named script in `build_logs/<dir>/`.
  Each table says which runs it comes from (run uids, or the script and its log folder).
- **Speed claims** follow `AGENTS.md`: the same lane and plan for both arms, at most two runs per
  configuration, answers checked. Quality claims name their reference and noise floor.
- **A dropped "Next" item moves to `DEFERRED.md`** with its reason and what would close it.

---

```markdown
# <L><NNN>: <subject> (<YYYY-MM-DD opened>)

## Status

| | |
| --- | --- |
| State | open / paused (why) / closed (YYYY-MM-DD) |
| Best result | one line: the number, the lane, the commit or run uid |
| Open question | the one thing not known yet |
| Next step | the next concrete action (a command or a section of this note) |

Commits: `<sha>` (pushed / local). Harness: `build_logs/<dir>/` (git-ignored). Related: [<note>](<file>).

## 1. Hypothesis

What should change and why: the mechanism, the expected size of the effect, and what would prove it wrong.

## 2. Conditions

Model and quant, backend and build, cards and plan (`serve.ps1 ... -Json` or the lane), context and prompt
level, KV type, speculative settings, voltage state (`lab tuning`), and what is held fixed between arms.

## 3. Baseline

The current best on the same lane, measured in the same session (not taken from an old note).

## 4. Results

Dated sections, one per step (4a, 4b, ...). Each gives the command or lane, the table (with its run uids or
script), the answers and the hashes, and the reading.

## 5. Decision

Kept (default on, switch to turn it off), kept off (why), or rejected (why, and which commit removed it).
Quality evidence for a kept change: `lab gate <backend>`, KLD against the named reference.

## Next

- Open items in priority order. Each one names what would close it.
```
