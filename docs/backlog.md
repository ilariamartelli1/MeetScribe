# Independent enhancement backlog

This is an unordered list of enhancement ideas that can be selected independently
of the numbered delivery plan. Sprint 4 and Sprint 5 are on hold; an idea may be
selected before, between, or after their work. Adding an idea does not schedule
or approve its implementation.

## Rules

- List order does not indicate priority or implementation order.
- Record only real prerequisites in `Depends on`; sprint completion is not an
  implicit dependency.
- The user selects an item before implementation. Refine its scope and
  acceptance criteria when selected.
- Keep completed items as history and update their status only when the work is
  verified.

## Items

### ENH-001 — Test prompt-injection resistance

- Status: idea
- Goal: Evaluate whether instructions embedded in untrusted transcript content
  can influence minutes generation or reconciliation.
- Acceptance criteria: Add representative adversarial transcript cases for
  single-window and multi-window processing; check that injected instructions
  are not followed, legitimate meeting content remains supported by citations,
  and results are reported without claiming complete injection protection.
- Depends on: none
- Notes / references: Existing prompt-construction tests check how untrusted
  text is represented; model-behavior evaluation is a separate concern.

### ENH-002 — Video input support

- Status: idea
- Goal: Accept MP4 and other appropriate video formats, extract only the audio,
  and process it through the existing MeetScribe workflow.
- Acceptance criteria: Support MP4 and other formats selected during refinement;
  extract audio without processing video frames and pass it to the existing
  audio workflow. Keep the supported format set and file-size limits unresolved
  until the item is selected.
- Depends on: none
- Notes / references: Supported formats and file-size limits remain open
  product and implementation decisions.

### ENH-003 — Architecture diagrams

- Status: done
- Goal: Document MeetScribe's architecture in contributor-maintainable Mermaid
  diagrams.
- Acceptance criteria: Create diagrams for the high-level MeetScribe flow,
  Python module interactions (including jobs and workers), and Docker/uv
  structure. Verify each diagram against the implemented code and configuration.
- Verification: [Architecture diagrams](diagrams/README.md) cross-checked
  against the Python modules, Dockerfile, Compose files, `pyproject.toml` and
  `uv.lock`.
- Depends on: none
- Notes / references: A job-lifecycle/state-transition diagram covering
  transcription and minutes jobs, cancellation, and result retention was added
  as well.

### ENH-004 — Include input filename in export names

- Status: done
- Goal: Make transcript and minutes downloads identifiable by the recording
  they came from.
- Acceptance criteria: Include the uploaded input filename in transcript and
  minutes download names, for example
  `MeetScribe-transcript-inputname.txt` and
  `MeetScribe-minutes-inputname.txt`. Use a safe filename component and retain
  the appropriate output extension.
- Depends on: none
- Verification: Unit API tests and the browser flow verify transcript TXT,
  minutes TXT, and minutes JSON filenames, including safe handling of input
  paths. The browser uses the server-provided UTF-8 download name.
- Notes / references: Applied consistently to the available transcript and
  minutes export formats.

## Entry template

Copy this template when adding an idea. Assign a stable `ENH-NNN` ID.

```markdown
### ENH-NNN — Short title

- Status: idea
- Goal:
- Acceptance criteria:
- Depends on: none
- Notes / references:
```

Use `idea`, `ready`, `in progress`, `awaiting review`, `done`, or `on hold` for
the status. An item marked `done` should link to its verification or report.
