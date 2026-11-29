Retrieval on 50 FinanceBench questions (embedder: BAAI/bge-small-en-v1.5)

| mode | page recall@5 | page recall@10 | page MRR | doc recall@5 |
|---|---|---|---|---|
| dense | 0.38 | 0.46 | 0.22 | 1.00 |
| bm25 | 0.20 | 0.24 | 0.17 | 0.64 |
| hybrid | 0.32 | 0.46 | 0.21 | 0.96 |

Questions where `bm25` missed the evidence page in the top 10 (error analysis):
- What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response to the question by relying on the details shown in the cash flow statement.
- Assume that you are a public equities analyst. Answer the following question by primarily using information that is shown in the balance sheet: what is the year end FY2018 net PPNE for 3M? Answer in USD billions.
- Is 3M a capital-intensive business based on FY2022 data?
- What drove operating margin change as of FY2022 for 3M? If operating margin is not a useful metric for a company like this, then please state that and explain why.
- If we exclude the impact of M&A, which segment has dragged down 3M's overall growth in 2022?
- Does 3M have a reasonably healthy liquidity profile based on its quick ratio for Q2 of FY2023? If the quick ratio is not relevant to measure liquidity, please state that and explain why.
- Does 3M maintain a stable trend of dividend distribution?
- Answer the following question as if you are an equity research analyst and have lost internet connection so you do not have access to financial metric providers. According to the details clearly outlined within the P&L statement and the statement of cash flows, what is the FY2015 depreciation and amortization (D&A from cash flow statement) % margin for AMD?
- Does AMD have a reasonably healthy liquidity profile based on its quick ratio for FY22? If the quick ratio is not relevant to measure liquidity, please state that and explain why.
- What are the major products and services that AMD sells as of FY22?