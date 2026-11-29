Agent evaluation – self-check OFF – 25 questions

| metric | value |
|---|---|
| **Correct vs expert answer (LLM judge)** | 0.86 (n=21) |
| Faithful to sources | 0.52 (n=25) |
| Evidence page retrieved | 0.86 (n=21) |
| Right report retrieved | 1.00 (n=21) |
| Citations are real ids | 1.00 (n=25) |
| Has a citation | 1.00 (n=23) |
| Refused when it should | 0.50 (n=2) |
| Used the company filter | 1.00 (n=23) |
| Used the calculator | 0.44 (n=25) |
| Avg searches / steps | 1.4 / 5.5 |
| Avg tokens / seconds | 13596 / 7.1 |

Correct by FinanceBench question type:
| type | correct |
|---|---|
| domain-relevant | 0.79 (n=14) |
| metrics-generated | 1.00 (n=3) |
| novel-generated | 1.00 (n=4) |

Reference point: the FinanceBench paper reports GPT-4-Turbo with a shared vector store answered incorrectly or refused on 81% of its 150 open questions (arXiv 2311.11944).