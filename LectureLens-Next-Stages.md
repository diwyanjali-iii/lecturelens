# LectureLens — next stages to build

**Roadmap as of 2 December 2026**

Start with the PDF source viewer. LectureLens already finds a passage and records its page number. The next improvement is to let a student check that passage against the original slide while keeping their question and results on screen.

## Stage 1 — Open the cited PDF page beside a result

- [ ] Add a **View source** action to PDF search results. Pass the saved document ID and the cited page number to the viewer.
- [ ] Serve the PDF from the signed-in user's library through an inline preview route. Keep the existing download action available.
- [ ] On desktop, show the page beside the results. On a narrow screen, show it below the selected passage. Switching results should update the preview and preserve the question.

**Acceptance test:** In a test account, import the ITSA introduction PDF and ask “How much are the assignment and exam worth?” Open the page 2 result and verify that the slide shows 40% for the assignment and 60% for the exam. Select a result from another page and check that the viewer follows it. Verify that another account cannot open the first account's PDF through its preview link.

## Stage 2 — Search across all modules

- [ ] Add an **All modules** option to the library landing page. Keep the existing search box inside each module for focused study.
- [ ] Reuse the current embedding and ranking code. For an all-module query, include passages from every module owned by the signed-in user and rank them together.
- [ ] Label each result with its module, lecture title, filename, and source location. PDF results should open in the Stage 1 viewer.

**Acceptance test:** Import related lectures into two modules and ask a question covered by both. Verify that all-module search can return passages from either module. Repeat inside one module and check that every result belongs to it. Repeat with a second account to check that its results stay private.

## Stage 3 — Validate the search release

- [ ] Use a small set of shareable lectures and write five study questions with expected files and pages before running the searches. Include a paraphrased question and one whose answer appears on an image-only slide.
- [ ] Record the first result, the rank of the expected passage, and whether **View source** opens the correct slide. Use these observations to distinguish ranking issues from OCR or citation issues.
- [ ] Run the automated tests and repeat one import-to-search session offline after the models are cached. Document how to start the app and try the sample lecture in the README.

**Release checkpoint:** A student can follow the README, import a lecture, find a relevant passage, and verify it on the cited slide. Save the five-question results with the release so future changes can be compared against them.

## Optional study features from the original proposal

Flashcards were removed by request. Stages 4 and 5 apply if you decide to bring the study-card workflow back.

| Stage | What to build | Acceptance test |
| --- | --- | --- |
| 4 — Draft and review flashcards | Use lecture definitions, keywords, and labelled facts to draft editable questions and answers. Retain the source citation and let the student choose which cards to save. | Generate drafts from a sample lecture, edit one answer, save it, and verify the saved card against its cited passage. |
| 5 — Export to Anki | Use `genanki` to export selected, reviewed cards as an `.apkg` deck. Include the lecture and source location on the answer side. | Import the deck into Anki and check its card count, question fronts, answer backs, and citations against the selection. |

The [original project proposal](LectureLens-Project-Proposal.md) also lists local LLM question generation and handwritten-note OCR as future improvements. Evaluate those after the core workflow using representative notes.
