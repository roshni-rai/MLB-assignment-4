# Steps before submitting
1. Unzip, then copy the four supplied CSVs into `data/` (git-ignored; do not commit them).
2. `pip install -r requirements.txt`
3. `python build_external.py "Roshni <surname>" your@email` (needs internet; downloads many large filings, so allow a while).
4. Read its log: spot-check that the text snippets look like business descriptions and note any NO DOCUMENT rows.
5. `python make_vectors.py --evaluate` (rewrites stocks.csv and managers.csv).
6. `python check_tables.py stocks.csv managers.csv`
7. Paste the "Content CV beta=1" line into design.md. If it shows Test 2 near 0.5, say so there honestly.
8. Commit make_vectors.py, build_external.py, external.parquet, stocks.csv, managers.csv; push; run `git rev-parse HEAD`; fill the two lines in answers.md.
9. Delete this file.
