# HW4 design

## Data and cutoffs
I use the four 2025 quarter-ends; the script drops any report filed after 2 March 2026. A quarter counts for an investor–stock pair only if the investor filed and the stock had listed, so pre-listing quarters are not treated as rejections.

From outside I take each company's SIC code (EDGAR submissions API, current record) and a business description from a dated filing: for established stocks the last 10-K, 20-F or 40-F filed by 2 March 2026; for listings the last full registration statement filed strictly before the IPO date. The first 4,000 characters of the business section, prefixed by the SIC description, are embedded locally with bge-base-en-v1.5 at the pinned revision. Text, dates, URLs and embeddings are in `external.parquet`.

## Investors and traded stocks
Let z_ij be the share of eligible reports in which investor i holds stock j, and n_j the number of investors who ever held it. I take the rank-16 truncated SVD of X_ij = z_ij / (n_j + 1)^0.25. Investors get U·Σ^½ and stocks V·Σ^½. The damping stops widely held stocks dominating the 16 directions. Signs are fixed, so reruns agree.

## New listings
A 2026 listing has no holdings, so its vector is

v = unit(a + (p − b)),

where a is the mean direction of 2025 H2 listings that have holders (who buys new issues at all), p is a similarity-weighted average of the directions of traded stocks (what this particular business resembles), and b is the average of that quantity over the traded stocks themselves. Similarity is the cosine of centred text embeddings plus 0.15 for the same two-digit SIC code, passed through a softmax with temperature 0.08. All centring uses traded stocks only, so one 2026 prospectus never affects another listing's vector.

2025 listings blend their holdings vector with this content vector, with weight n/(n+5) on holdings. Those with no holders use content alone.

## Choosing the method and 16 dimensions
The task fixes 16 dimensions; SVD gives the best squared-error approximation of X at that rank. I compared plain SVD, several popularity and breadth normalisations, weighted alternating least squares, and recency weighting on simulated Test 3 and a small IPO check.

| Backtest (fit through → outcome) | Score |
|---|---|
| Test 3, June → December 2025 | 0.637 |
| Test 3, March → September 2025 | 0.616 |
| Test 3, September → December 2025 | 0.637 |
| Q4 listings, one common IPO vector from Q1–Q3 (AUC) | 0.904 |

Damping popularity by the power 0.25 was close to the best on all four. The differences from plain SVD are within about 0.01, so I do not claim a clear winner. Weighted least squares did no better and was weaker on the September fit. Recency weighting did not help.

The IPO check has only six listings. It says investors who bought earlier IPOs tend to buy later ones, which is why a anchors every new listing.

## Testing the content step
Five-fold cross-validation over 2025 H2 listings hides a fold's holdings, refits, and predicts them from content. Test 2 pairs are compared only within a fold, because each fold has its own space. This check uses other listings' December holdings, so it is not time-honest.

Result with the submitted settings: [PASTE the "Content CV beta=1" line from `python make_vectors.py --evaluate`].

The neighbour settings (0.15, 0.08, weight 1 on p − b, shrinkage 5) were set in advance, not tuned.

## Limits
Missing positions may reflect mandates or allocation, not lack of interest. Only 33 recent listings have holders, so the IPO anchor rests on little data. Embedding only the opening of the business description misses risk factors, size and valuation. SIC codes come from the current EDGAR record, which could differ from the code at listing. The 2026 IPO market may attract different buyers from 2025's.
