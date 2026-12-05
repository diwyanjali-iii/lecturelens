# LectureLens — next stages to build

**Updated 5 December 2026**

Stages 1 and 2 are complete in the development version. Stage 3 records the original validation and the latest repeatable evaluation.

## Stage 1 — Open the cited page or slide

- [x] Add **View source** to PDF search results. Each preview uses the document and one-based page number from the citation.
- [x] Render the page on demand from the signed-in account’s library. Keep the original file link available for download.
- [x] Place the inline PDF preview beside the result on desktop and below it on smaller screens. Add **Open page** for a larger preview in LectureLens.
- [x] Add **Open slide** to PowerPoint (`.pptx`) results. LibreOffice renders the cited slide when available. Otherwise the viewer shows text from that slide. Hidden slides keep their original position in the deck.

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

Lesson 1 is the Introduction lecture. Lesson 2 is CPU Architecture. Every PDF preview in the returned results matched the page image rendered directly from the original PDF. A separate scoped search returned only the selected module. The suite at that stage had **20 passing tests**, including account isolation, batch imports, title changes, and access controls for cited pages and slides. A separate visual check used a sample PowerPoint deck with a hidden slide to verify the cited slide numbers.

### Next validation pass — completed 4 December 2026

- [x] Select expected citations from real PowerPoint decks before running the searches.
- [x] Run the same questions within a module and across **All modules**. Record the rank and verify the previews.
- [x] Revisit the OCR-heavy ITSA question with OCR enabled and disabled. Compare the retrieved passages with the original pages.

The temporary test library held four real PowerPoint decks from Data Structures & Algorithms (DSA) and Systems Analysis and Design (SAD), plus two IT Solution Architecture (ITSA) PDFs. LectureLens used the cached MiniLM model on CPU with network access disabled for model loading. Ranks refer to the first matching passage at the expected citation. The web interface returns five passages.

#### PowerPoint ranking

| Module | Study question | Expected citation | First result | Within module | All modules |
| --- | --- | --- | --- | ---: | ---: |
| DSA | Can I use linear search on an unsorted array, and what is its main drawback? | Searching Algorithms, slide 11 | Searching Algorithms, slide 22 | 2 | 2 |
| DSA | What ordering does binary search require, and how much of the remaining array does it discard per comparison? | Searching Algorithms, slide 12 | Searching Algorithms, slide 19 | 3 | 3 |
| DSA | After a dequeue operation, which queue index moves and which item is returned? | Queues, slide 8 | Queues, slide 8 | 1 | 1 |
| SAD | Which estimation technique combines an optimistic, most likely and pessimistic duration? | Planning an Information Systems Project, slide 5 | Planning an Information Systems Project, slide 5 | 1 | 1 |
| SAD | Which type of bar chart illustrates the project schedule? | Planning an Information Systems Project, slide 13 | Planning an Information Systems Project, slide 13 | 1 | 1 |
| SAD | In a UML activity diagram, what is the condition in square brackets beside a decision arrow called? | UML Activity Diagram, slide 11 | UML Activity Diagram, slide 6 | Outside top 5 | Outside top 5 |

The expected citation ranked first for **3 of 6** questions and appeared in the top five for **5 of 6**, in both scopes. The six questions returned the same top-five order in both scopes. The first linear-search result covered unsorted arrays and omitted the performance drawback. The first binary-search result covered efficiency and omitted the sorted-array requirement. A separate check put the UML guard slide **6th** for the original phrasing and **1st** when the question explicitly used “guard.”

#### Citation previews

All **27 distinct PowerPoint slide previews** and **5 distinct PDF page previews** matched the cited slide or page. The PowerPoint reference was a full-deck LibreOffice export of each original. All PDF previews and 20 PowerPoint previews matched pixel for pixel. Seven slides had minor rendering differences affecting less than 0.46% of pixels per slide, and the cited slide was the closest reference match in every case.

#### OCR follow-up

| Test | First result | Rank of expected page 13 |
| --- | --- | ---: |
| ITSA with OCR disabled | Introduction, p. 3 | Outside top 5 |
| ITSA with OCR enabled | Introduction, p. 17 | 2 |
| All modules with OCR enabled | Introduction, p. 17 | 2 |

Pages 13 and 17 had no embedded text. OCR made page 13 searchable and recovered the processor-versus-whole-machine comparison, although it flattened the comparison table and introduced stray characters. Page 17 discusses how hardware and software layers fit together in the hospital example. Its first-ranked passage does not directly answer the question. Page 13 gives the direct comparison.

In a separate test with the same ranking model and corpus, replacing OCR output with transcribed text from the original pages did not put page 13 first. It stayed second when only page 17 was cleaned and moved to third when page 13 was cleaned, whether or not page 17 was also cleaned. OCR determined whether the expected page could be found. The first-place result persisted after correcting the text of the two pages.

The automated suite passed all **20 tests** in this baseline.

### Repeatable evaluation — 5 December 2026

The evaluation script reads questions and expected citations from a JSON manifest or a CSV question list. It runs in a temporary library and reports Recall@1, Recall@5, and MRR@5. Save the results as JSON to compare future runs on the same questions.

| Study question | Expected citation | OCR off | OCR on |
| --- | --- | ---: | ---: |
| What ordering does binary search require, and how much of the remaining array does it discard per comparison? | DSA · Searching Algorithms, slide 12 | 1 | 1 |
| What is the difference between CPU architecture and computer architecture in the hospital example? | ITSA · Introduction, page 13 | Outside top 5 | 1 |

In the two-question follow-up, both MiniLM and BGE Small gave the same ranks within a module and across **All modules**. Recall@1, Recall@5, and MRR@5 were each **0.50** with OCR off and **1.00** with OCR on. This follow-up covers two documents and two questions. The larger validation set above remains the baseline for a broader comparison.

The development version passed **30 automated tests**. Browser checks covered the cited answer flow, keyboard access to Settings and the lecture replacement dialog, and contrast on the Settings save button in both themes.

Run the evaluation from the development checkout:

```bash
uv run python -m lecturelens.services.evaluate --demo
uv run python -m lecturelens.services.evaluate cases.json --ocr both --json-out results.json
uv run python -m lecturelens.services.evaluate cases.json --baseline results.json
```

## Recently implemented

- [x] Hybrid search, cross-encoder reranking, slide-aware passages, glossary expansion, and a low-confidence fallback.
- [x] Local answers with verified excerpts and citations from retrieved passages.
- [x] Background indexing, file replacement, duplicate detection, scanned-page checks, handwriting OCR, and a configurable PDF limit.
- [x] Argon2id password hashing, form protection, login rate limits, upload limits, private library backup and restore, model settings, one-command setup, and a GitHub Actions workflow configured in the development version.

## Optional study features from the original proposal

Flashcards were removed by request. Stages 4 and 5 apply if you decide to bring the study-card workflow back.

| Stage | What to build | Acceptance test |
| --- | --- | --- |
| 4 — Draft and review flashcards | Use lecture definitions, keywords, and labelled facts to draft editable questions and answers. Retain the source citation and let the student choose which cards to save. | Generate drafts from a sample lecture, edit one answer, save it, and verify the saved card against its cited passage. |
| 5 — Export to Anki | Use `genanki` to export selected, reviewed cards as an `.apkg` deck. Include the lecture and source location on the answer side. | Import the deck into Anki and check its card count, question fronts, answer backs, and citations against the selection. |

Broader ranking and handwriting benchmarks can build on the completed checks above. The [project proposal](LectureLens-Project-Proposal.md) describes the current implementation, and the [feature roadmap](LectureLens-Future-Functionalities.md) lists the remaining study and workspace features.
