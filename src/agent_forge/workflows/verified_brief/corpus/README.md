# Sample corpus - fictional data

Everything in this directory is invented sample data for the `verified_brief` workflow pack.
"Northwind Robotics", "Castellan & Rook LLP", "Halvorsen Freight", "Lanternfish Capital",
"Orrin Precision", the "Meridian Basin" market and every figure quoted here are fictional.
Nothing in these files is a statement about any real company, person, product or market.

The set is built to exercise the workflow, not to be realistic:

- `02_fy2025_press_release.md` and `03_auditor_memo.md` disagree on FY2025 revenue.
- `04_investor_deck_notes.md` and `05_customer_analysis.md` disagree on annual customer churn.
- No document says anything about intellectual-property disputes or court cases, so a
  question on that topic has no coverage and must produce an explicit evidence gap.

The workers skip this README when they retrieve sources, and the gate rejects it as a source
(`SOURCE_EXCLUDED`): a `README*` file documents a corpus, it is not evidence. To use your own material, replace
these files (plain `.md` / `.txt`, one topic per paragraph) or see the pack README.
