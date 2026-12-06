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
