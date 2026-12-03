# LectureLens — next stages to build

**Updated 3 December 2026**

## Stage 1 — Show the cited PDF page

- [x] Add **View source** to PDF search results. Each preview uses the document and one-based page number from the citation.
- [x] Render the page on demand from the signed-in account’s library. Keep the original file link available for download.
- [x] Place the preview beside the selected result on desktop and below it on smaller screens.

## Stage 2 — Search across modules

- [x] Add **All modules** as a search scope. A module page still defaults to that module.
- [x] Rank matching passages together across the signed-in account’s modules.
- [x] Show the module, lecture title, filename, and source location on each result.

## Stage 3 — Validate the search release

I imported two real ITSA lectures into a temporary test account and ran five questions with the cached model offline. I selected the expected citations before running the searches.

| Question | Expected source | First result | Expected rank |
| --- | --- | --- | ---: |
| How much are the assignment and exam worth? | Lesson 1, p. 2 | Lesson 1, p. 2 | 1 |
| What am I expected to learn about CPU architecture? | Lesson 1, p. 3 | Lesson 1, p. 3 | 1 |
| What is the difference between CPU architecture and computer architecture in the hospital example? | Lesson 1, p. 13 (OCR) | Lesson 1, p. 17 | 2 |
| Which register points to the next instruction the processor should fetch? | Lesson 2, p. 9 | Lesson 2, p. 9 | 1 |
| What are addressing modes used for when locating an instruction's operand? | Lesson 2, p. 19 | Lesson 2, p. 19 | 1 |

Lesson 1 is the Introduction lecture. Lesson 2 is CPU Architecture. Every PDF preview in the returned results matched the page image rendered directly from the original PDF. A separate scoped search returned only the selected module. The automated tests also exercise account isolation, unauthenticated preview requests, and out-of-range pages.

## Optional study features from the original proposal

Flashcards were removed by request. Stages 4 and 5 apply if you decide to bring the study-card workflow back.

| Stage | What to build | Acceptance test |
| --- | --- | --- |
| 4 — Draft and review flashcards | Use lecture definitions, keywords, and labelled facts to draft editable questions and answers. Retain the source citation and let the student choose which cards to save. | Generate drafts from a sample lecture, edit one answer, save it, and verify the saved card against its cited passage. |
| 5 — Export to Anki | Use `genanki` to export selected, reviewed cards as an `.apkg` deck. Include the lecture and source location on the answer side. | Import the deck into Anki and check its card count, question fronts, answer backs, and citations against the selection. |

The [original project proposal](LectureLens-Project-Proposal.md) also lists local LLM question generation and handwritten-note OCR as future improvements. Evaluate those after the core workflow using representative notes.
