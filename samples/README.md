# Samples

- `clear_request/`: `"Data Analyst, Bangalore"` — runs end-to-end with no clarifying questions (`questions.json` is `[]`) and produces a Competitive brief from 28 postings.
- `ambiguous_request/`: `"Engineer, Texas"` — triggers the `interrupt()` clarification loop (discipline and metro area), then produces a Competitive brief from 37 postings with text-extracted USD salary bands.
- `niche_request/`: `"Marine Biologist, Shimla"` — triggers the 3-attempt broaden loop (title variants, date range, country-wide search) and produces a Low-confidence brief from 4 postings.
