GitHub: <repository link>
Commit: <commit hash>

**1.** AUC is the share of holder–non-holder pairs in which the holder scores higher, so any strictly increasing change to the cosines leaves it unchanged. A non-rank statistic is d′: the holder minus non-holder mean cosine, divided by pooled standard deviation. On my six Q4-listing check it averaged 1.76 (AUC 0.90). It shows how far apart the groups are, which AUC does not. It can mislead with outliers, skew, unequal variances or very few holders.

**2.** I minimise ‖X − PQᵀ‖²_F over rank-16 P, Q, where X_ij = z_ij/(n_j+1)^¼, z_ij is the share of eligible reports holding j, and n_j counts holders. A missing holding is a zero with the same loss weight as a holding, although it may not mean dislike. Pre-listing and unfiled quarters are excluded from z. Sixteen dimensions can lose niche mandates and idiosyncratic positions; my construction also ignores position size.

**3.** Yes. Test 1 ranks investors within each listing, so one shared vector can still rank frequent IPO buyers first. In my check, a common vector scored 0.90 AUC on six Q4 2025 listings. On Test 2, cos(i,A) = cos(i,B) and cos(j,A) = cos(j,B), so both sides are equal: every comparison ties and the score is exactly 0.5. A high Test 1 score may therefore reflect general appetite for IPOs, not company–investor fit.

**4.** Follow-on offerings: similarity could shortlist non-holders likely to want more supply of a listed company; I would want order-book and allocation records, tested on later deals. Investor-relations targeting: a company could prioritise roadshow meetings with well-matched non-holders; I would want evidence that meetings with high scorers lead to new, lasting positions more often than meetings chosen by sector or fund size, ideally through a randomised pilot.

**5.** First, a position may be mechanical or constrained: benchmark tracking, hedging, a merger or spin-off can produce holdings without active interest. Second, 13F is a quarter-end snapshot, so an IPO allocation sold quickly disappears, and shorts are not reported. I would add the bank's indications of interest from past bookbuilds, comparing scores with who asked for shares, including investors who received none.

**6.** The advantage would shrink where banks use the same public data. It would shift to private order books, relationships and judgement. Banks might crowd the same high-scoring investors, who could become more selective. Companies might word prospectuses to resemble popular businesses. Investors outside the shortlist would see fewer deals, and because the tool later learns from who bought, that exclusion could reinforce itself. Deliberately contacting some lower-ranked investors would help test this.
