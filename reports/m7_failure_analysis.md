# Failure analysis: best RAG with Typhoon, test split

**What was read:** 15 wrong answers, drawn at random (seed 42) from the 58 wrong answers out of 300.
"Wrong" means the judge (j2) gave coverage 0 or found a contradiction.
Labels per question: `m7_test_failure_labels.csv`.

## Causes

| Main cause | Count | Answers |
|---|---|---|
| Retrieval miss (correct section not in the top 3) | 5 | 2, 3, 4, 5, 10 |
| Misread law (right section available, rule applied wrongly or missed) | 4 | 1, 8, 13, 15 |
| Wrong section used, although the correct one was retrieved | 3 | 7, 9, 14 |
| Doubtful reference (the law text supports the model's answer) | 2 | 6, 11 |
| Thai language issue (question misread) | 1 | 12 |

In 10 of the 15, the correct section **was** retrieved. Eight of those are model errors; two are doubtful references.

## Patterns

1. **Rules with exceptions or conditions.** The model keeps one part and drops the other: the ban without
   "unless all partners consent" (13), or the exemption without the general rule (15).
2. **Long lists of prohibitions.** The answer is one item in the list; the model says "not found" although
   the section was ranked first (1, 8).
3. **Similar wording, wrong rule.** The model uses the top-ranked section, which shares words with the question,
   although the correct one is lower in the top 3 (7, 14).
4. **Vague questions.** Some name no law or company type, and several laws could answer them (10, 14).
5. **Benchmark errors.** In 6, the reference gives the outcome for the opposite case in section 48. In 11, it cites
   the rule on what is *not* a securities business. The judge only sees the reference, so it marks these as wrong.

## Limits

- 15 answers are few: read the counts as a rough guide, not as rates. For example, 2 of 15 doubtful references has a
  95% interval of about 2% to 40%.
- The labels come from one reader who saw a suggested cause from an AI assistant first, so they are not independent.
  The reader is not a lawyer.
- Only wrong answers were read, so this says nothing about references that wrongly *favour* the model.
- No scores or labels were changed after this reading, and nothing was tuned on it.
