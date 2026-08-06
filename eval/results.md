# Eval Results

- Examples: 15
- Overall verdict accuracy: 80.0%
- Retrieval recall@5 (correct article in top-5): 60.0%
- Citation grounding rate (pass/fail verdicts backed by a real, verifiable quote): 100.0%
- Flagged-violation precision: 100.0%
- Flagged-violation recall: 77.8%  (this is the number that matters most -- missing a real violation is worse than a false alarm)

## Accuracy by lexical overlap between clause and article

| Overlap bucket | Accuracy | Why it matters |
|---|---|---|
| zero | 40.0% | Clause shares ~no words with the article it violates -- proves semantic retrieval+reasoning, not keyword matching. |
| low | 100.0% | Weak wording overlap, tests calibration. |
| medium | 100.0% | Some shared vocabulary. |
| high | 100.0% | Clause text closely echoes the article's own language. |

## Per-example results

| ID | Expected | Predicted | Correct | Grounded | Overlap |
|---|---|---|---|---|---|
| eval_001 | fail | fail | ✅ | ✅ | high |
| eval_002 | fail | fail | ✅ | ✅ | medium |
| eval_003 | pass | pass | ✅ | ✅ | medium |
| eval_004 | fail | unclear | ❌ | ✅ | zero |
| eval_005 | pass | pass | ✅ | ✅ | medium |
| eval_006 | fail | fail | ✅ | ✅ | high |
| eval_007 | fail | fail | ✅ | ✅ | zero |
| eval_008 | fail | unclear | ❌ | ✅ | zero |
| eval_009 | pass | pass | ✅ | ✅ | high |
| eval_010 | fail | fail | ✅ | ✅ | medium |
| eval_011 | pass | pass | ✅ | ✅ | low |
| eval_012 | fail | fail | ✅ | ✅ | medium |
| eval_013 | pass | unclear | ❌ | ✅ | zero |
| eval_014 | fail | fail | ✅ | ✅ | zero |
| eval_015 | unclear | unclear | ✅ | ✅ | low |