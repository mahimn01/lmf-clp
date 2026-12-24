# LMF-CLP: what the paper will say for each outcome of the real-mail experiment

Written 2026-12-23 01:30 EST. None of the three models had seen any question yet: the development run was still waiting for the GPU.
The rules come from `experiments/PREREG_EMAIL_QA.md` (Section 7). This file only fixes the wording and where each number goes.

**Section title for every outcome:** "Questions about Real Mail" (Section 4, before the specifications and the news).

**Which models count.** A model that fails Section 9 is named with its two control numbers and nothing else. "In all n models" needs the
same verdict from every model that finishes and passes. If fewer than two do, every sentence names the model.
An interval above zero also lies above -5, so "raises accuracy" in one model and "no loss above 5 points" in another may be summed up as
"no loss above five points in any model", with the gain credited to the model by name. Nothing else may be summed up.

## The colleague (T1, an estimate)
Always: "From passages, a colleague who received the asked message gets X to Y% of the questions right, and from the joint summary
Z to W%." Followed by: "The direction follows from the audiences: p% of the colleagues may read the joint entry."
- Never "significantly", because T1 is not a test.
- The number to be proud of or to worry about is X, next to the share right with no notes and with the full text. Both controls stand in
  the same paragraph.

## The owner (T2 passages, T3 per-message summaries, T4 same-audience summary, each minus the joint summary)
- **raises accuracy:** "The owner gets d points more right from ... than from the joint summary."
- **no loss above 5 points:** "For the owner we found no loss above five points."  Not "splitting is free".
- **costs accuracy:** "Splitting costs the owner d points." This sentence then also goes into the abstract, the introduction and the
  conclusion, next to the colleague's gain.
- **unclear:** "The test leaves open whether splitting costs the owner accuracy: d [lo, hi]."
- T2 goes into the abstract, because passages are the per-source store of the rest of the paper. T3 and T4 stay in the section.
- T4 is about Section 3.3 (merging only mail with the same audience). In 356 of the 1,096 sets the same-audience entry is one message and
  equals that message's own summary, so T4 is also shown for the entries that really merge two to five messages.

## Wrong answers
The older news runs found that retrieval declines less and errs more. The section says whether the share of wrong answers from passages
is higher or lower than from the joint summary, for the owner, with both shares. It is a secondary result: no p-value, no "significant".

## Threads
"In threads, where p% of the colleagues may read the joint entry, ..." with the colleague's two shares and T2 and T3 for the owner. If the
threads do not finish, the section says nothing about them and the appendix says that they were planned and not run.

## Always stated in the main text
1. The colleague is someone who received the asked message.
2. Passages keep the original text of every message, so that store is larger, but the model never sees more tokens than the joint summary has.
3. Every question needs one message, which favors storage per message. The store is handed over, so nothing has to be searched for.
4. A language model wrote the questions.

## Correction, 2026-12-23 01:52 EST, still before any model ran

An independent review found that the colleague is not always a recipient: in 358 of the 1,096 sets (and 75 of the 274 threads) the drawn colleague sent the asked message. So the fact that is always stated reads "the colleague sent or received the asked message". Two more facts belong to T4 wherever it is described: the same-audience entry holds messages from outside the five in 695 sets, in 463 of them one that is later than all five, so T4 compares two ways to store a finished archive. Nothing else in this note changes.

## Addition, 2026-12-23 11:47 EST, before the repeated development run and before any main question

A joint summary that reaches its limit lacks its end. If that happens in more than 10% of the sets of any model that counts, the section says after the owner's result: "The joint summary was cut off at its limit in x, y and z% of the sets. Without those sets, passages differ from it by a, b and c points." The appendix gives all three comparisons without those sets, whatever the share. The verdicts, and with them the abstract and the conclusion, still come from the planned tests on all sets. If the sign of T2 changes without the cut-off sets in a model, the section says that too, in a sentence written by hand.

## Addition, 2026-12-23 12:11 EST, after a second independent review and before the repeated development run

The rules for what may be claimed stay as they are. The wording changes in these places, and `scratch/clp_mail_outcome.py` writes the sentences:

- **The owner's results name the stores.** "For the owner, passages score d points above (or below) the joint summary with <models>" replaces "The owner gets d points more right" and "Splitting costs the owner d points". A test compares two stores on supplied sets, so no sentence speaks of splitting in general.
- **No loss above 5 points:** "For passages, each model's 95% interval excludes a loss of five points or more (d)." This replaces "we found no loss above five points", which could be read as if the data had shown no loss. The appendix says that this check uses each interval on its own, without a correction for several tests.
- **T1:** "The joint summary cannot score above the p% of colleagues who may read it" replaces "The direction follows from the audiences".
- **The colleague with a fixed room** always stands in the main text, right after the room for passages is explained: "With a fixed room of 200 tokens, the colleague gets X to Y% right." If the result with the fixed room is worse than with the matched room by more than five points in any model, the abstract and the introduction give the fixed-room range too.
- **"Passages let a colleague use the memory"** may head the paragraph only if passages minus no notes, among colleagues who may not read the joint entry, has an interval above zero in every model that counts. Otherwise the heading is neutral.
- **Summaries at their limit:** "The joint summary reached its length limit in x, y and z% of the sets. Among the other sets, passages differ from it by a, b and c points." This replaces the sentence of 11:47. Such a set can still have a summary that leaves out a fact, so no sentence calls these summaries complete.
- **The abstract** may leave out a gain for lack of room, but never a loss or a test that stays open.
- **A model that is dropped or does not finish** is named with the reason.

## Addition, 2026-12-23 12:47 EST, during the repeated development run and before any main question

Nothing here depends on a result, and the rules for what may be claimed stay as they are.

- **The abstract's fixed sentences are shorter.** With the range for a fixed room in it, 84 of 168 possible outcomes gave abstracts of more than 200 words, which is the workshop's limit. Now: "so merging can leave only the owner" for "so merging can leave no reader but the owner"; "of entries merging five consecutive messages" for "of the entries that merge five consecutive messages"; "avoids this" for "avoids the loss"; "per-file retrieval scores above joint summaries" for "retrieval from individual files scores above a joint summary". All 248 outcomes tried have 182 to 200 words.
- **Cuts for a long outcome.** If the real sentences push the main text past page 8, these sentences go, in this order and only as many as needed: (1) the conclusion's sentence that threads and repositories with overlapping rosters keep their readers more often; (2) the example of Microsoft's code owners; (3) the numbers on the time span of same-audience groups, which stay in the table; (4) two pointers to appendices become one sentence; (5) the sentence on RAPTOR. None of them is about the mail questions.
