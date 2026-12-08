"""Run once, online: fetch SIC codes and dated filings from EDGAR, embed them,
write external.parquet.

  python build_external.py "Your Name" you@example.com
"""
import html
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "70e8c52057794ed37381f7da00a03097927500a7"
CUTOFF = "2026-03-02"
ANNUAL = ["10-K", "20-F", "40-F"]
PROSPECTUS = ["S-1", "S-1/A", "F-1", "F-1/A", "S-11", "S-11/A"]
FALLBACK = ["10-12B", "10-12B/A", "S-4", "S-4/A", "F-4", "F-4/A"]
HERE = os.path.dirname(os.path.abspath(__file__))
session = requests.Session()


def get(url):
    for attempt in range(4):
        time.sleep(0.15 + attempt)   # stays under SEC's 10 requests per second
        r = session.get(url, timeout=60)
        if r.status_code == 200:
            return r
    r.raise_for_status()
    raise RuntimeError(f"failed: {url}")


def filing_list(cik):
    j = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    frames = [pd.DataFrame(j["filings"]["recent"])]
    for extra in j["filings"].get("files", []):
        frames.append(pd.DataFrame(get("https://data.sec.gov/submissions/" + extra["name"]).json()))
    return j, pd.concat(frames, ignore_index=True)


def plain_text(raw):
    raw = re.sub(r"(?is)<(script|style|ix:header)\b.*?</\1>", " ", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return re.sub(r"\s+", " ", text).strip()


def business_section(text, annual):
    """First 4,000 characters of the business description."""
    if annual:
        starts = [m.start() for m in re.finditer(r"(?i)item\s*1\s*[.:\u2014-]*\s*business\b|item\s*4\s*[.:\u2014-]*\s*information on the company", text)]

        def length(s):   # table-of-contents hits are followed at once by the next item
            end = re.search(r"(?i)item\s*(1a|5)\b", text[s + 10:])
            return end.start() if end else len(text) - s

        if starts:
            best = max(starts, key=length)
            return text[best:best + 4000]
    else:
        for m in re.finditer(r"(?i)prospectus summary", text):
            hit = re.search(r"(?i)\b(overview|our company|our mission|who we are)\b", text[m.end():m.end() + 6000])
            if hit:
                s = m.end() + hit.start()
                return text[s:s + 4000]
    return text[5000:9000] if len(text) > 9000 else text[:4000]


def pick_document(cik, filings, forms, last_date):
    ok = filings[filings.form.isin(forms) & (filings.filingDate <= last_date)]
    for r in ok.sort_values("filingDate", ascending=False).head(8).itertuples():
        if not r.primaryDocument:
            continue
        url = (f"https://www.sec.gov/Archives/edgar/data/{cik}/"
               f"{r.accessionNumber.replace('-', '')}/{r.primaryDocument}")
        text = plain_text(get(url).text)
        if len(text) > 30000:   # skips exhibit-only amendments
            return r.form, r.filingDate, url, text
    return None


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    session.headers["User-Agent"] = f"{sys.argv[1]} {sys.argv[2]}"
    companies = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype={"listing_date": str})
    rows = []
    for c in companies.itertuples():
        info, filings = filing_list(int(c.sec_cik))
        if c.status == "established":
            doc = pick_document(c.sec_cik, filings, ANNUAL, CUTOFF)
        else:   # strictly before the IPO date
            day_before = str((pd.Timestamp(c.listing_date) - pd.Timedelta(days=1)).date())
            doc = (pick_document(c.sec_cik, filings, PROSPECTUS, day_before)
                   or pick_document(c.sec_cik, filings, FALLBACK, day_before))
        form, date, url, text = doc if doc else ("", "", "", "")
        section = business_section(text, c.status == "established") if text else ""
        rows.append(dict(stock_id=c.stock_id, sic=str(info.get("sic", "")),
                         sic_description=info.get("sicDescription", ""),
                         form=form, filing_date=date, url=url, text=section))
        print(c.stock_id, c.ticker, form or "NO DOCUMENT", date, section[:70])

    model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    for r in rows:
        body = " ".join(x for x in [r["sic_description"], r["text"]] if x)
        chunks = [body[i:i + 1600] for i in range(0, len(body), 1600)][:3]
        if chunks:
            v = model.encode(chunks, normalize_embeddings=True).mean(0)
            r["embedding"] = (v / np.linalg.norm(v)).astype(float).tolist()
        else:
            r["embedding"] = None
    pd.DataFrame(rows).to_parquet(os.path.join(HERE, "external.parquet"), index=False)
    print("Wrote external.parquet; documents missing:", sum(not r["text"] for r in rows))


if __name__ == "__main__":
    main()
