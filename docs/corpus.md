# The tool-selection corpus (WP-3.2)

**Export:** `src/<package>/corpus/export.py`: stdlib only, runs standalone.
**This export:** from a nightly snapshot `20260925T065501Z`, bundle format `/4`
(2026-09-26). Earlier builds:
- `/1` (2026-09-25) ordered by rowid;
- `/2` added the daemon's goal and the result facts;
- `/3` fixed three things a review found: the conversation order, which
  outcome belongs to which call, and which truncation facts are really
  known.

`/4` changes only the conversation order, because LCM's `turn_index` turned out
to have duplicates ([below](#4-lcms-turn_index-defect-2026-09-26)). The
headline numbers are `/4`'s; the detailed tables further down are still `/3`'s
where they say so.
**Numbers here are aggregate counts only.** The corpus itself lives in
`data/corpus/` on the Mac, gitignored, and nowhere else.

## What a row is

One model round of a Prometheus loop run, seen from `before_model_call`,
which is where hooks/1.0 puts the `tool_choice` decision point. A run starts
at a user-side text message. That is a person's message, or one the loop
injected: a task result, the file-mutation verifier's report, an
orchestrator message.

| Field | Meaning |
|---|---|
| `goal` | Prometheus's own `_human_message_from` at the run's start. **The daemon owns this definition**; the export mirrors it, and `tests/test_goal_parity.py` pins the mirror to the daemon's answers. It is `""` at the start of a run the loop injected after a turn that used tools: the latest user-role, provenance-`user` message is then a tool result. Truncated to 2,000 chars; `goal_chars` is the full length. |
| `trigger` | Provenance of the message that started this run: `user`, `task_supervisor`, `file_mutation_verifier`. The loop's mid-run `orchestrator` feedback (a malformed call, a stripped reply) continues its run instead of starting one. |
| `round` | 0-based round within the run. |
| `prior` | Every call made earlier in this run, as **facts** (never result text): `tool`, `ok`, `exit_nonzero`, `result_chars`, `truncated`. A fact nothing recorded is `null`, never a guess (see "Result facts"). |
| `surface` | The session id's prefix (`beacon`, `telegram`, `desktop`, …). |
| `model` | The model the run was on (from telemetry), or null. |
| `session`, `turn`, `id` | Hashes. Raw session ids never enter a row. |
| `chosen` | The tools the model called this round, in order. |
| `correct` | The subset that **succeeded**. This is the label. |
| `none_correct` | The round answered in text and ended the run: no tool was right, so abstain is the right answer. |
| `labeled` | `none_correct`, or at least one call succeeded. Rows whose every call failed are unlabeled and are not scored. |
| `outcomes` | Per call: the same facts, telemetry's `error_type`, and whether a telemetry row was matched (`telemetry`) or not (`lcm`). |
| `split` | `train` / `val` / `test`, by time (below). |

Never in a row: the round's own thinking or text, tool inputs, tool outputs,
raw session ids.

## Where the data comes from

- **Decisions and outcomes come from `telemetry.db` `tool_calls`:** tool,
  success, `error_type`, model and time. Calls carry `session_id` only since
  **2026-08-15 17:41 UTC**, so the corpus starts there.
- **The context lives in `lcm.db`**, not in telemetry: the human message,
  the run and round structure, and the order of calls. `tool_calls` has no
  user message, turn or round. Both files are read **read-only, from
  snapshots only**.
- **Conversation order (`/4`).** Each session is read in **rowid (persist)
  order**, and `turn_index` isn't used for order at all: it has duplicates,
  a defect in LCM.
  - **Lifetimes.** A **lifetime** ends at a daemon start that telemetry
    recorded (the daemon registers its tools at start-up:
    `subsystem_runs`, `tool_registration`), and only when the next row is
    an incoming message. The daemon never speaks first, so a session that
    carries on through a recorded start didn't restart; another process
    registered its tools there.
  - **The goal scan.** Runs and the goal scan never cross a lifetime, just
    as the daemon's in-memory history doesn't cross a restart (rehydrate is
    off by default).
  - **The known cost.** A message sent while a run is going is persisted at
    once, before that run's own rows, which are written at its end. In
    persist order, the interrupted run's later rounds pair with that
    message, where `turn_index` would have the true prompt order.
    - The LCM audit (Prometheus worktree `lcm-turn-index`,
      `docs/audits/LCM-TURN-INDEX-DUPLICATES.md`) counted **about 660 such
      mid-turn rows** on the daemon host, mostly in the sessions with duplicates.
    - Only 3 are in the 96 sessions without duplicates.
    - This is the price of the for-now rule until LCM's fix (offset anchored
      to the store's MAX+1) makes `turn_index` trustworthy again.
  - **`/3`, superseded.** `/3` sorted each lifetime by `turn_index`, and
    read a repeated index as a restart.
- **Which turn a call belongs to.** LCM timestamps are persist times; a
  telemetry row is written when its tool finishes, before that persist. So
  each call belongs to the first run in its session whose last persisted row
  is not earlier than the call.
- **Which outcome belongs to which call.** `ok` comes from LCM's
  `tool_result.is_error`, which is exact per `tool_use_id`. A telemetry row
  adds `error_type` (and so the exit fact). It is matched by name and `ok`
  within a small window after the previous round's rows. Within a round,
  telemetry's order is not the transcript's: read-only tools run first.

### Never the live file

The export opens only snapshots: a Prometheus `db_snapshot` set (`VACUUM
INTO` from a read-only source, marked `.written-by-db-snapshot`), or a copy
made by the export's own `snapshot` command. It refuses anything else. It
opens them with `immutable=1`, so reading takes no locks. This export read
the nightly set; nothing touched `~/.prometheus/telemetry.db` or
`~/.prometheus/data/lcm.db`.

The `snapshot` command copies a live file when a fresher copy is needed. It
uses the sqlite backup API from a `mode=ro` source, so it can't write. It
copies in small steps (64 pages by default) with a pause between them. Each
step takes the source's shared lock and releases it before returning, so no
lock is held across time.

### Regenerating

The corpus is built on the daemon host and streamed back, so `lcm.db` never
leaves the host:

```bash
S=~/.prometheus/db-snapshots/<ts>
ssh <daemon-host> python3 - export --telemetry $S/telemetry.db --lcm $S/data/lcm.db --out - --examples 4 < src/<package>/corpus/export.py > data/corpus/tool_choice.jsonl 2> data/corpus/export_report.json
```

`stderr` gets only aggregates and redacted examples. Every error message is
withheld unless `--debug` is passed, because an exception can quote a row.

## `/4`: LCM's `turn_index` defect (2026-09-26)

**The defect.** Duplicate `turn_index` values were found in the daemon's LCM
store. On this snapshot, 16 of 112 sessions have them, and 8,678 rows share an
index with another row. One chat holds 81% of those rows.

**What it did to `/3`.** `/3` read a repeated index as a daemon restart.
- **Restarts.** Of its 289 lifetime boundaries, **197 had no daemon start
  recorded** between the two rows. They were in 6 sessions, and 8,249
  messages sat in lifetimes that began at one.
- **Goals and rows.** Those false boundaries cut the goal scan, and they
  dropped 283 assistant rows as "before the first user text".
- **Sorting.** Sorting by `turn_index` never interleaved duplicates inside
  one lifetime: 0 cases.
- **Reach.** The corpus leans on those sessions: 93% of `/3`'s labeled train
  rows, 83% of val and 52% of test came from a session with duplicates.
- **Why `/3` was built that way.** It was built to place mid-turn messages by
  prompt order. In the 16 affected sessions its detector flagged 1,997 rows
  "persisted ahead of their turn", against 3 in the other 96. Only about 660
  of those are genuine mid-turn messages, by the LCM audit's count; the rest
  were the defect's collisions.

**`/4` against `/3`** (same snapshot, same code otherwise):

| | `/3` | `/4` |
|---|---:|---:|
| lifetimes | 401 | 232: 120 restarts recorded and followed by an incoming message; 17 recorded starts sessions carried on through |
| rows | 6,768 | 7,032 |
| labeled: train / val / test | 3,237 / 1,631 / 1,551 | 3,435 / 1,684 / 1,550 |
| none-correct: train / val / test | 294 / 63 / 90 | 296 / 66 / 89 |
| runs | 469 | 455 |
| transcript calls in the era | 7,123 | 7,424 |
| … matched to a telemetry row | 6,227 | 6,835 |
| assistant rows before the first user text (left out) | 283 | 8 |

**Every number built on `/3` is superseded.** That covers WP-3.3's
baselines, WP-3.4's Laya runs, the act-or-abstain detector and the
done-signal probe. WP-3.4b's comparison rescores the baselines on `/4`
(`docs/results/WP-3.4b-jev.md`). Laya keeps the weights WP-3.4 trained on
`/3`'s train split.

**Re-export after LCM's fix deploys.**
1. A new nightly snapshot taken after the fix.
2. Check `turn_index` has no duplicates in sessions written after the fix
   (the bundle's `order` stats count them).
3. Decide whether to go back to prompt order for those sessions.
4. Rescore through `compare`.

Sessions written before the fix keep their duplicates unless LCM repairs
them, so persist order stays right for them.

## The `/3` export (snapshot 2026-09-25), superseded by `/4`

### Sources

| | Count |
|---|---:|
| `tool_calls` rows | 31,433 |
| of which `_loop_transition` (synthetic, not a call) | 15,019 |
| real calls with no `session_id` (ephemeral, or before 2026-08-15) | 6,237 |
| real calls with a `session_id` | 10,177 (92 sessions) |
| `lcm_messages` rows | 18,879 (112 sessions, 401 daemon lifetimes) |

### Alignment

| | Count |
|---|---:|
| transcript `tool_use` blocks in the era | 7,123 |
| … `ok` from LCM's exact `is_error` | 7,098 |
| … with a matched telemetry row (adds `error_type`) | 6,227 |
| … no outcome at all | 25 |
| telemetry calls inside an LCM run | 8,200 |
| telemetry calls with no LCM run (session never persisted to LCM, or after its last run) | 1,962 |

### Rows

| | All | train | val | test |
|---|---:|---:|---:|---:|
| rows | 6,768 | 3,412 | 1,681 | 1,675 |
| runs | 469 | 305 | 70 | 94 |
| sessions | 55 | 38 | 7 | 16 |
| labeled | 6,419 | 3,237 | 1,631 | 1,551 |
| unlabeled (every call failed) | 349 | 175 | 50 | 124 |
| **none correct** | **447** | 294 | 63 | 90 |
| **none-correct share of labeled** | **7.0%** | 9.1% | 3.9% | 5.8% |
| labeled tool rows | 5,972 | 2,943 | 1,568 | 1,461 |
| from (UTC) | 2026-08-15 | 2026-08-15 | 2026-09-12 15:55 | 2026-09-17 01:08 |
| to (UTC) | 2026-09-24 | 2026-09-12 | 2026-09-17 | 2026-09-24 20:01 |
| largest single session's share | | 47.9% | **63.2%** | 23.2% |

Held out by **time**, by run. The newest 20% of runs are test, and the 15%
before them are validation. A run never straddles two splits, and rows are
written in time order, never shuffled.

Excluded:
- 455 runs from before the session-id era;
- 15 runs from `smoke:` and `probe:` sessions;
- 12 text rounds that didn't end their run;
- 283 assistant rows in the 8 lifetimes that open mid-turn, with no user
  text before them in their lifetime (probably a rollback and retry). They
  can't be placed with confidence, so they are counted and left out.

### Class balance (first correct tool, labeled tool rows)

| Tool | All | train | val | test |
|---|---:|---:|---:|---:|
| bash | 4,716 (79.0%) | 2,388 | 1,174 | 1,154 (79.0%) |
| edit_file | 553 | 172 | 203 | 178 |
| read_file | 314 | 195 | 77 | 42 |
| write_file | 140 | 36 | 65 | 39 |
| task_create | 68 | 35 | 24 | 9 |
| grep | 30 | 30 | 0 | 0 |
| memory | 29 | 6 | 16 | 7 |
| web_fetch | 23 | 10 | 4 | 9 |
| task_output | 22 | 21 | 1 | 0 |
| web_search | 15 | 7 | 1 | 7 |
| vault_search | 14 | 9 | 0 | 5 |
| glob | 12 | 11 | 0 | 1 |
| tool_search | 11 | 3 | 0 | 8 |
| 9 more tools | 25 | 18 | 4 | 3 |

The option catalog has 46 tools: every tool that ever succeeded in telemetry,
with the latest description it was advertised with. 122 rounds had more than
one correct tool.

### Context fields

| Field | Filled |
|---|---|
| goal | 96.3% of rows non-empty. The rest are injected runs after a tool round, as the daemon's definition gives. Median 113 chars, p90 7,133, max 30,124 |
| prior calls | 93.1% of rows (all but round 0) |
| model | 89.3% |
| round | 0: 466 · 1: 326 · 2: 249 · 3+: 5,727. Runs are long: median 3 rounds, p90 47, max 198 |
| surface | beacon 4,111 · telegram 1,925 · desktop 495 · other 179 · voice 23 · ios 21 · web 13 · beacon-verify 1 |
| trigger | user 6,519 · task_supervisor 182 · file_mutation_verifier 67 |

**Not recorded anywhere, so not in the corpus:**
- **The advertised tool list per turn.** `subsystem_runs` `tool_advertisement` rows record only counts. So the options are the catalog of every tool seen, not the table the model actually had.
- **Exit code values.** Only bash has one (`ToolResult.metadata["returncode"]`), and metadata is never persisted. See "Result facts".
- The route decision, the profile, and the workspace.

### Result facts

Per earlier call, what open code knew, and how much of it the records kept.
The percentages are over all 237,949 earlier-call entries across the rows,
so long runs weigh more.

| Fact | Where it comes from | Recorded for |
|---|---|---|
| `tool`, `ok` | LCM `tool_result.is_error`, exact per call (telemetry only where no result block exists) | all but 25 calls |
| `exit_nonzero` | Only bash has an exit code, and its value is never persisted (it lives in `ToolResult.metadata`). What is recorded: a matched telemetry row with `error_type = nonzero_exit` means it ran and exited non-zero; a bash success means exit 0, because bash sets `is_error = returncode != 0`. | 77.5%; 3.5% of those were non-zero |
| `result_chars` | Length of the result as LCM stored it, which is what the model received after open code's truncation. A result microcompaction later replaced with a stub (`[microcompacted]`, `[content pruned`) has no recorded size. | 79.9%; median 324 chars |
| `truncated` | Open code's own cut notices, matched only where open code writes them: the truncation layers for any tool, and the tools' own notices. `True` when a notice is there. `False` only for tools that always mark their cuts (bash, web_fetch, browser, vault_search, vault_read, wiki_query). `null` for tools that can cut silently: read_file's 200-line default, grep and glob limits, the lcm_* slices. | 61.2%; 0.60% of those were cut |

### Redacted examples

Every piece of text is withheld (the export prints only its length; the lengths are dropped here too). `prior` is shortened. These are shapes from the first build.

```
{"split": "test", "surface": "beacon", "round": 1, "goal": "<redacted>", "prior": ["bash:ok"], "chosen": ["tool_search"], "correct": ["tool_search"], "none_correct": false}
{"split": "train", "surface": "other", "round": 0, "goal": "<redacted>", "prior": [], "chosen": [], "correct": [], "none_correct": true}
{"split": "train", "surface": "beacon", "round": 38, "goal": "<redacted>", "prior": ["task_create:ok", "bash:ok", "…"], "chosen": ["bash"], "correct": ["bash"], "none_correct": false}
```

## What this corpus is, and isn't

It holds **only what the model picked**. "Correct" means the model picked
it and it succeeded; nothing says another tool wouldn't have been better.
A backend scored on it is a **pipeline smoke test**. The routing proof comes
later, from the ladder.

## Findings from building it

1. **Neither of LCM's orders is the conversation.**
   - **`turn_index` restarts** with the daemon. 7,468 rows repeat a
     (session, turn_index) already used; there are 289 restarts in 16 of
     112 sessions. Collisions are still being written: the newest rows of
     duplicate groups date to 2026-09-20 (261), 09-21 (335) and 09-24 (26).
   - **rowid is persist order,** not prompt order, for messages sent mid-run.

   The first build ordered by `turn_index` alone, and alignment fell to 3,406
   calls. `/1` and `/2` ordered by rowid. `/3` splits each session into
   daemon lifetimes and sorts each by `turn_index`. 282 of the 289 restarts
   open cleanly with user text; 8 lifetimes open mid-turn and their 283
   assistant rows are left out. Prometheus's own `ORDER BY turn_index`
   readers are affected too. A separate Prometheus investigation covers
   them; nothing here touches Prometheus.
2. **Telemetry's order within a round is not the transcript's.** Read-only
   tools run first, concurrently. Matching by name and position paired
   same-name calls wrongly. `/3` takes `ok` from LCM's exact `is_error`, and
   matches telemetry by name and `ok` only for `error_type`.
3. **A missing truncation notice proves nothing for tools that cut
   silently.** `/2` reported `truncated = false` for them. `/3` reports
   `null`, and matches notices only where open code writes them, so a tool
   reading Prometheus's own source doesn't count as cut.
4. **One session is 63% of validation** and 48% of train. Thresholds chosen
   on validation inherit that session's habits.
5. **1,962 calls with a session id have no LCM run** (19% of them). 1,951
   are in 47 sessions that don't appear in `lcm_messages` at all:
   - 1,521 calls in 2 sessions with no prefix;
   - 298 in 22 `desktop:` sessions;
   - 99 in 14 `ios:` sessions;
   - 27 in 4 `coding:` sessions;
   - 6 in `beacon:` and `web:` sessions.

   Why those desktop and iOS sessions have no transcript is not known.
6. **A call the adapter renamed can't be matched to telemetry.** LCM keeps
   the model's name; telemetry keeps the repaired one. Its `ok` is still
   exact, from LCM, but its exit fact is unknown. This is a known limit.
7. **Bash is 79% of labeled tool rows.** A majority-class chooser looks good
   on accuracy and is useless. Hence the split by none-correct.

## Privacy rules (hard)

- The corpus lives only in `data/` on local developer machines. Rows never go
  in git or PRs; they leave the machine only after `pii-filter/1`, only with
  the owner's explicit approval, and only with `data_collection: deny`, as in
  the hosted evaluations in `docs/results/`. Site-specific filter terms are
  resolved from `INSTINCT_PRIVACY_TERMS` if set, else `<repo_root>/data/privacy_terms.txt`
  (independent of working directory); off-machine paths fail closed if the
  file is missing, and result metadata records `site_terms_loaded` plus the
  file's SHA-256 (never its contents).
- Only aggregate counts and redacted examples are ever printed.
- `.gitignore` ignores `data/` and data extensions. `scripts/check_no_data.py`,
  run by `scripts/hooks/pre-commit`, refuses any staged file that is under
  `data/`, has a data extension, is a SQLite file, is a corpus bundle, or is
  over 2 MiB. Enable it once per clone:
  `git config core.hooksPath scripts/hooks`.
