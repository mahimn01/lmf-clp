# Analysis Plan: Questions about Real Mail (`PREREG_EMAIL_QA`)

**First written:** 2026-12-22 22:27 EST. **Second version:** 2026-12-22 23:57 EST. **This version:** 2026-12-23 01:52 EST, after an independent review of the plan and the code. None of the three models below had seen any of these questions at any of these times.
**Status:** A local plan kept with the code. It was not deposited in a public registry.
**Script:** `experiments/exp4_email_qa.py`.

**What we had seen by then**
- Counts: usable questions, the length of the sets, how many messages each colleague can read.
- Seven example questions. A script masked the names, but three first names came through.
- One test of the code with a small model (Qwen3.5-0.8B, not used here) on a few development sets. Its outputs were deleted.

## 1. Why

The email study (Section 3.1 of the paper) has real audiences and no questions. The question-answering study (Section 4) has questions and no real audiences. This experiment has both, on the same mail. It asks:

1. When a colleague who received a message asks about it, how often does the assistant answer correctly from its stored notes?
2. When the mailbox owner asks, does splitting the notes by message cost accuracy?

## 2. Data

- **Mail:** the Enron archive, the cleaning rules and the non-overlapping sets of five consecutive messages of `PREREG_EMAIL_AUDIENCE` (Section 3 and the "recent mail" row of Section 4). Nothing is redefined, and the script stops if the number of cleaned messages differs.
- **What the models see:** each message with its From, Date, Subject, To and Cc lines and its text. Hidden copies (Bcc) are left out, because other readers never saw them. Every kind of note and the passages start from this same rendering.
- **Questions:** EnronQA (Ryan et al., 2025), test split, revision `c0b3a919`, SHA-256 `9684fe7d...`. Every question is about one message and comes with one right and two wrong answers. A language model wrote them from that single message. For all 1,483 sampled questions our copy of the message has the same text as theirs.
- **Dropped questions:** two of the three answers are equal after lower-casing and removing punctuation, or an answer reads like a refusal (fixed word list in the script). A refusal would clash with the option "The notes do not say".
- **Usable set:** at least one message has a kept question, and the five rendered messages have at most 20,000 characters together. The same limit holds for the messages behind the same-audience entry.
- **Sample:** the 142 mailboxes with at least eight usable sets. Five of them, drawn at random, form the development sample (12 sets each, and up to 12 threads). The other 137 give eight sets each, 1,096 in total, with one question per set.
- **Who asks:** the owner, and one colleague drawn at random from the other people on the asked message. Every result about colleagues is about people who were on the message they ask about. In 358 of the 1,096 sets the colleague sent it, in the others they received it.
- **Known in advance from counts:** the colleague may read the joint entry in 1.55% of the sets and may read 1.57 of the five messages on average. In 97.8% of the sets the joint entry has no reader but the owner.
- **Overlap:** no message is asked about in two mailboxes. 56 of the 1,096 sets share some message with a set of another mailbox, so we treat mailboxes as independent. Six of the 113 development sets contain a message that is also in a main set.
- **Shared random numbers:** the recent sets and the threads of a mailbox are drawn with the same seed, by mistake (the seed uses the length of the words "recent" and "thread", which is six for both). Each sample is random, but the threads are not an independent repeat.

## 3. What the assistant has stored

The model that answers also writes the notes, before it sees the question. Limits are counted in its own tokens.

| Name | Stored | Who may use it |
|---|---|---|
| Joint summary | one summary of the five messages | people on all five messages |
| Per-message summaries | one summary per message | the people on that message |
| Per-message passages | the original text. When a question arrives, the messages the asker may read are cut into passages of at most 60 words, ranked with BM25 and packed up to **the length of the joint summary of the same five messages** | the people on that message |
| Same-audience summary | one summary of up to five consecutive messages with exactly the same other readers as the asked message | the people on those messages |

- **Room:** every summary may use 80 tokens per message it covers, so a joint summary may use 400. The prompt asks for at most 40 words per message, so that few summaries run into the limit.
- **Passages never get more tokens than the joint summary**, including the lines that name the message. A test checks this. A difference between the two therefore cannot come from more evidence at question time. The store itself is larger, because it keeps the original text. If not even the best passage fits, the model answers without notes, and we count these cases. The shared limit depends on a summary that the colleague usually may not read. It is a device to keep the comparison fair; a real system would use a fixed limit.
- **The same-audience entry holds other messages than the joint one.** In 695 of the 1,096 sets it includes messages from outside the five, and in 463 of these at least one is later than all five. T4 compares two ways to store a finished archive. It does not isolate the effect of grouping.
- **Controls:** the full text of the messages the asker may read, and no notes at all.
- **Left out on purpose:** a joint entry that kept original passages would answer the owner exactly like the per-message passages and would shut out the same colleagues as the joint summary.

## 4. Asking

Every store gets the same prompt: the notes, the question, the three answers in a random order that is fixed for each question, and "D. The notes do not say". We compare the model's scores for the four letters and take the highest, so there is nothing to parse. The four scores are computed in float32 from the last hidden state, because bfloat16 scores can tie. If two best scores are still equal, the earlier letter counts, and we report how often that happens. Outcomes: **right**, **wrong**, **declined** (D), or **no entry** (nothing stored that the asker may read). "No entry" counts as not right.

## 5. Models and order

Qwen3.5-4B, Granite-4.2-8B as a second model family, and Qwen3.5-9B, always in this order. `bfloat16`, thinking off, greedy decoding, one run each, on a Mac Studio. Round *n* is the *n*th set of every mailbox. The main run goes in three steps:

1. The two controls (full text and no notes) for all eight rounds and all three models. A model that fails Section 9 stops here, so no time goes into its notes.
2. Notes and answers for rounds 1 to 4, for every model that is left.
3. Notes and answers for rounds 5 to 8, in the same order.

**When we stop.** On 1 January 2027 at 12:00 EST. A model that has not finished step 3 by then is analysed with rounds 1 to 4, and one that has not finished step 2 is left out. Only the clock decides this. We do not look at the results of step 2 before step 3 is over or the clock has run out. The queue script keeps this order, and the analysis refuses four rounds before the clock has run out, missing or double rows, and a model that did not pass Section 9.

## 6. Development run

We run all stages on the development sample for each model before the main run. It can change four things, and we record each change in Section 11:

1. **Batches.** We score 24 different questions, with prompts of very different length, alone and in batches, and write six notes both ways. If the batch changes more than one of the 24 letters, that model gets one prompt at a time from then on. The script does this by itself.
2. **Prompt.** We may revise the answer prompt once, for all models, if on the development sample any model answers more than 20% of the questions right with no notes, is right in less than 70% with the owner's full text, or puts less than 90% of the probability of its first token on the four letters. Then the development run is repeated.
3. **Length.** If more than 10% of the joint, per-message or same-audience summaries of any model reach their token limit, all models are asked for 30 words per message in place of 40 and the development run is repeated once. We report the share that still reaches the limit.
4. **Batch size**, if a model runs out of memory.

No other accuracy from the development sample changes anything. After it we freeze the script (SHA-256 in Section 11) and start the main run. Development mailboxes never enter a result.

## 7. Planned analysis

The unit is the mailbox: its questions are averaged first. Intervals are 95% bootstraps over mailboxes (10,000 draws). p-values come from flipping the signs of whole mailboxes (10,000 draws). Seed 20261223.

**T1, an estimate.** For a colleague who received the asked message: the share answered right from per-message passages, minus the share answered right from the joint summary. We give the interval and no test. The direction follows from the audiences, because 98% of these colleagues may not read the joint entry. The new information is how many answers the per-message store gets right.

**T2 to T4, tests.** For the owner, the difference in the share answered right. Holm's correction runs over the three tests of a model.

| Test | Difference |
|---|---|
| T2 | per-message passages minus joint summary |
| T3 | per-message summaries minus joint summary |
| T4 | same-audience summary minus joint summary |

- "Costs accuracy" if the interval is below zero with adjusted p below 0.05. "Raises accuracy" if it is above zero with adjusted p below 0.05. "No loss above 5 points" if the lower end is above -5. Otherwise "unclear".
- A sentence without a model's name needs the same verdict from every model that finishes and passes Section 9, and the paper says how many that is. If fewer than two do, we report each model by name and claim nothing in general.
- The paper reports T1 to T4 for every model that finishes, whatever they show.

## 8. Secondary results (intervals, no p-values)

- Right, wrong and declined shares for every store and asker, next to the share answered right with no notes at all.
- Colleagues with per-message summaries, the same-audience summary and full text.
- Accuracy when the model must choose one of the three answers: the same scores without D, not a new prompt. A colleague without an entry then gets the scores without notes.
- Results by how many of the five messages the colleague can read.
- T4 by the number of messages behind the same-audience entry. In 356 of the 1,096 sets it covers the asked message alone and is the same text as that message's own summary.
- The owner's results by the position of the asked message in the set, which would show a joint summary that runs out of room.
- Length of the notes, and the share that reach the limit.

**Threads.** The same protocol for email threads (same definition as in the email study, at most 20,000 characters), two for each main mailbox, 274 in total. There is no same-audience entry, so Holm's correction covers T2 and T3. A colleague may read the joint entry in 62.8% of them, so this shows the other side. Threads run after the main sample of all three models.

## 9. When we would not use a model as evidence

Judged on the main sample, from the two controls:

- it answers more than 20% of the questions right with no notes, although it may pick D, or
- it is right in less than 70% of cases with the owner's full text.

We would then report the two numbers, run nothing else on that model and draw no conclusion from it.

## 10. Known limits and privacy

- Every store is handed the entry that covers the asked message. Nothing has to be found among other entries, so errors of search over a whole mailbox are left out.
- Each question needs one message only. That favours per-message storage. A question that needs several messages could favour the joint summary.
- The questions often name the sender or the subject, which helps keyword search.
- Recipients are observed readers, not an access list, and the asker is simulated.
- An assistant might merge messages in smarter ways than five at a time.
- EnronQA's card names no licence. We redistribute none of it.
- No message, name, address, question, answer or summary is saved in the repository or printed. The working file with text stays outside the repository, and so do the rows with one result per question, because a mailbox number could be traced back to a name. The repository receives averages only.

## 11. Changes

**Between the first version and this one, before any run of the three models:**
- eight sets per mailbox in place of four, and at least eight usable sets in place of five;
- summaries get 80 tokens per message everywhere (the same-audience summary had 400 whatever its size), with a requested length below the limit;
- T1 is an estimate and no longer a test, so Holm's correction covers three tests;
- the control without notes is judged with D allowed (it was a forced choice with a 60% limit);
- the order of the runs, the stopping rule, and what the development run may change;
- one result per question stays outside the repository.

**Between that version and this one, still before any run of the three models (2026-12-23 01:52 EST).** An independent reviewer read the plan and the code. We changed:
- code: batches count padding and the largest limit in the batch (44 of 1,048 planned batches had been above the limit);
- code: a run only continues rows made with the same script, sample, model and batch size, and every result file names them;
- code: `controls` judges the two controls alone, and notes of the main run are refused without a pass. `analyze` checks every row against the sample;
- code: letter scores in float32 and unrounded, with a rule for ties;
- check: 24 different questions, where the code had used eight questions with three kinds of notes. One prompt at a time is now the stated fallback;
- secondary results: mailbox averages with intervals for every group, for lengths and for the share at the limit, and the definition of the forced choice;
- wording: colleagues sent or received the asked message (we had written "received"), and what the same-audience entry holds.

The sample, the prompts, the stores, the tests, their verdicts and the stopping rule are the same as before. Rebuilding the sample gave the same file, byte for byte (SHA-256 `2a59f90c...`).

**How we read Section 6, still before any run of the three models (2026-12-23 02:47 EST).** Rules 2 and 3 use one number per model over the whole development sample, 60 questions on recent mail and 53 on threads, and every question or note counts once. For the probability on the four letters we take the lowest average over all stores and askers. The script that applies the rules prints these numbers and no other accuracy.

We rehearsed all stages on a CPU with Qwen3.5-0.8B, which is not part of this study, on one set of recent mail and one thread from each development mailbox. Every stage ran, and the code did not change.

**Number format, still before any run of the three models (2026-12-23 03:05 EST).** Section 5 says `bfloat16`, the format in which the weights are published. `float16` takes the same room and rounds less, and in short tests the GPU of this Mac multiplied faster in it, but numbers above 65,504 overflow. So each model first does the same small job in both formats: the check and all stages for the first two development sets of each mailbox (ten questions), every step in its own process. The `float16` answers use the notes written in `bfloat16`, so that both formats see the same 90 prompts. A model uses `float16` in the development run and in the main run if all four points hold. Otherwise it stays with `bfloat16`.

1. The job finishes in `float16`. The code now stops with an error if a score or an output is not a number, in either format.
2. The largest number inside the model, measured in `bfloat16`, is at most 16,376, a quarter of the limit. We record what goes into and comes out of every part of the model, for all prompts of the job and the five longest note prompts of the development sample. Raw attention scores may reach 51,500. With our GPU and PyTorch version, `float16` attention was still correct at four times that value.
3. Both formats pick the same letter for at least 95% of the 90 prompts.
4. All stages together take at least 15% less time in `float16`.

We judge every model alone, because all comparisons are made within one model. The comparison shows no share of right answers. The setup record of every run names its format, and rows from different formats are never mixed. The code is `experiments/exp4b_number_format.py`. The sample, the prompts, the stores, the tests and the stopping rule stay as they are.

**When the timing in point 4 counts, still before any run of the three models (2026-12-23 04:51 EST).** Other programs run on this Mac too, and at 04:24 today one of them filled the memory and stopped another experiment of ours. So during the small jobs a script writes down every five seconds how much memory is swapped out and how much GPU and processor time all other programs use. The desktop alone (moving wallpaper, terminal, window system) takes about 17% of the GPU's time. The timing of a model counts if all three points hold:

- the largest swap use of its two jobs differs by at most 4 GB;
- in neither job do other programs use more than 30% of the GPU's time or more than four processor cores on average;
- point 4 has the same answer if we count only the share of the GPU's time that other programs left to each job.

If one of them fails, both jobs of that model run once more, and the first pair is kept in a folder of its own. If the second pair fails too, the model stays with `bfloat16`. If point 1, 2 or 3 already decides for `bfloat16`, the timing is not judged. A job that stops because the computer ran out of memory is repeated and does not count as a failure of `float16`. `exp4b_number_format.py` got the switch `--disturbed` for this. The recording script belongs to our run scripts, which are not part of the repository.

**Correction to this timing rule, still before any run of the three models (2026-12-23 05:03 EST).** The 30% limit would have thrown out every pair of jobs because of the desktop. By the system's counter the moving wallpaper alone came to 28% of the GPU's time in our own measurement at 05:03, and to 38% to 41% in measurements that another session on this machine made shortly before and pointed out to us. Both are more than in our first measurement. The counter overstates what this takes away from a job. While that session had stopped the wallpaper's process (04:51:45 to 04:56:36, by its own record), our other experiment needed, by our log, 11.5 to 11.6 ms per token for the three questions it worked on, against 11.6 ms for the question before and 11.7 and 11.8 ms for the two after. The desktop draws in both jobs alike. So the second and the third point leave out the GPU time of the wallpaper and the window system, and the record lists it separately. The rest of the rule stays as it is. One consequence: with the desktop counted, the limit of 30% left about 13 points for all other programs, going by our first measurement. Now it leaves all 30.

**Jobs that are stopped from outside, still before any run of the three models (2026-12-23 06:13 EST).** At 06:05 today macOS ended another experiment of ours with the message "Impacting Interactivity": the screen had to wait too long for the GPU. Five test programs of another project were using the GPU at that moment. Such a stop says nothing about our job. So a small job that macOS stops, or that runs out of memory, starts again from nothing, and its time is that of a job without a break. There are at most three tries. If the third is stopped too, the job counts as not finished, and for `float16` that means that the model stays with `bfloat16` (point 1). This replaces the sentence above about jobs that run out of memory. All other steps continue from the rows they have saved. Rows are saved after every eight questions, and batches never reach across that boundary, so a stop does not change which prompts run together. The sample, the prompts, the stores, the tests and the stopping rule stay as they are.

**Memory, before any answer of Granite-4.2-8B or Qwen3.5-9B (2026-12-23 08:23 EST).** Qwen3.5-4B has finished both small jobs and runs in `float16`: largest number 172, largest raw attention score 445, the same letter for 90 of 90 prompts, 22% less time, and the timing counts. Then the check of Granite in `bfloat16` filled the memory. From 07:16 on it held 25 GB, while this Mac has 32 GB and other programs hold about 11 GB. Up to 9 GB were swapped out, and the job hardly used the GPU any more. We stopped it at 07:47, before it had saved anything.

PyTorch keeps GPU memory that a program has freed. By default it starts to give it back at 1.4 times the limit that macOS recommends, about 35 GiB here. That is more than this Mac has. The queue scripts now set this point to 80% of the limit (20 GiB) and stop with an error at 100% (25 GiB), as our other experiments on this Mac do. The settings change no calculation. We then tried the largest made-up jobs of the check again, without questions and without scores (`tools/mail_memory_trial.py`, outside the repository). Each prompt got 400 more tokens written:

| Model, `bfloat16` | Prompts x tokens | Tokens per batch | Seconds | Memory held | Largest swap |
|---|---|---|---|---|---|
| Granite-4.2-8B | 1 x 6,998 (the longest prompt) | | 55 | 19.6 GiB | 4.3 GB |
| | 8 x 2,600 | 24,000 | 205 | 24.5 GiB | 6.6 GB |
| | 8 x 1,100 | 12,000 | 87 | 20.9 GiB | 4.7 GB |
| Qwen3.5-9B | 1 x 7,506 (the longest prompt) | | 54 | 19.9 GiB | 7.0 GB |
| | 8 x 2,600 | 24,000 | 201 | 22.8 GiB | 8.7 GB |
| | 8 x 1,100 | 12,000 | 82 | 21.8 GiB | 4.5 GB |

About 4 GB were swapped out before these jobs began. With 24,000 tokens per batch both models push more memory out, and with 12,000 they do not. So by rule 4 of Section 6 Granite-4.2-8B and Qwen3.5-9B get 12,000 tokens per batch. The queue script passes the value to the check, and all later runs read it from there. The size is the same for both formats of a model.

Qwen3.5-4B keeps its finished pair of jobs, which ran with PyTorch's default settings, and 24,000 tokens per batch. From the development run on, it uses the new settings like the other two. The sample, the prompts, the stores, the tests and the stopping rule stay as they are.

**Number format, result (2026-12-23 09:53 EST, before the development run has shown any accuracy).** All four points hold for every model, so all three run in `float16`.

| Model | Largest number (limit 16,376) | Largest raw attention score (limit 51,500) | Same letter | Seconds, `bfloat16` | Seconds, `float16` | Less time | Cores used by other programs |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 172 | 445 | 90 of 90 | 325 | 253 | 22% | 0.9 and 1.5 |
| Granite-4.2-8B | 13,888 | 14,509 | 90 of 90 | 626 | 478 | 24% | 1.0 and 1.2 |
| Qwen3.5-9B | 362 | 412 | 90 of 90 | 555 | 436 | 21% | 0.9 and 0.9 |

Granite's largest number is close to our limit, which is a quarter of what the format can hold. If a number overflows in a later run, the script stops with an error. During the `bfloat16` job of Granite another project ran short processor tests on this Mac. They stayed far below the four cores that the timing rule allows, so the timing counts.

**First development run, and 30 words per message (2026-12-23 11:44 EST).** The development run began today at 09:51. By 11:39 Qwen3.5-4B had finished all stages, and Granite-4.2-8B had finished them on recent mail. The script that applies the rules, run for Qwen3.5-4B alone, printed:

| Qwen3.5-4B, 113 questions | Result | Allowed |
|---|---|---|
| Right with no notes | 0.0% | at most 20% |
| Right with the owner's full text | 97.3% | at least 70% |
| Lowest average probability on the four letters | 0.999 | at least 0.90 |
| Joint summaries at their limit | 49.6% of 113 | at most 10% |
| Per-message summaries at their limit | 16.2% of 469 | at most 10% |
| Same-audience summaries at their limit | 40.0% of 60 | at most 10% |

Rule 3 of Section 6 acts on any single model, so it was already decided: from now on all models are asked for 30 words per message, and the development run is repeated. We stopped the first run at 11:42, because the rest of it could not change this. We have looked at no other accuracy from it, and its files are kept in a folder of their own.

This number is the only change in the script. We do not repeat the checks of batches, memory and number format, because the change only asks for shorter summaries. In the repeated run the two controls of all models come first, so that rule 2 is decided before any summary is written. Rule 3 allows one repeat. We report the share of summaries that still reaches the limit, whatever it is. The sample, the stores, the tests and the stopping rule stay as they are.

**One more secondary result (2026-12-23 11:47 EST, before the repeated development run and before any main question).** A joint summary that runs into its limit lacks its end, and that could make the other stores look better than they are. So the analysis also gives T2, T3 and T4 for the sets whose joint summary is complete, as intervals without p-values, next to the sets whose joint summary was cut off. The verdicts still come from all sets. If more than 10% of a model's joint summaries are cut off in the main run, the main text gives these shares and T2 without those sets. For this, `analyze` got one more entry and a test. No prompt, store or score depends on it.

**After a second independent review (2026-12-23 12:11 EST, before the repeated development run and before any main question).** A second reviewer read the plan, the code and the draft of the section. No accuracy was known to the reviewer or to us beyond the numbers in the table above. The sample, the prompts, the stores of Section 3, T1 to T4, their verdicts and the stopping rule stay as they are. We add secondary results (intervals, no p-values), fix two gaps in the rules and correct two sentences.

*Added results*

- **Passages with a fixed room.** The room for passages is the length of the joint summary, and that length depends on messages the colleague may not read. So owner and colleague also get passages with a room of 200 tokens in every set, on recent mail and in threads. That is about 30 words for each of five messages. The number was chosen before the repeated run and will not change. We report the share right, the change against the matched room and against the joint summary, how often other passages are shown than with the matched room, and how often no passage fits. T1 and T2 still use the matched room. The main text gives the colleague's share right with the fixed room next to the one with the matched room.
- **T1 in two parts.** T1 is the sum of a part from colleagues who may not read the joint entry, where only passages can give an answer, and a part from colleagues who may. We report both. For colleagues without a joint entry we also report passages minus no notes, with D allowed and as a forced choice.
- **Summaries that reach their limit.** This replaces the split of 11:47 above. We give T2, T3 and T4 for the sets in which no summary that the test compares reached its limit, and for the other sets: the joint summary for T2, the joint summary or the asked message's own summary for T3, the joint or the same-audience summary for T4. A summary that ends before its limit can still leave out a fact, so this is a check on cut-off text and on nothing else. If more than 10% of a model's joint summaries reach the limit in the main run, the main text gives the shares and T2 without those sets, as planned before.

*Rules*

- **The controls in the repeated run.** The entry of 11:44 says that they decide rule 2 before any summary is written. That is only half true. They can show early that the prompt has to change (too many right answers without notes, or too few with the full text). They cannot show that it passes, because the third point of rule 2 covers every store and asker, on recent mail and on threads. So a pass counts once all of them are checked. If rule 2 asks for a new prompt, the development run is repeated with that prompt and with 30 words. One revision of the prompt is allowed, as before.
- **If `float16` fails later.** The script stops when a number inside the model is not finite. If that happens to a model from now on, this model starts again from nothing in `bfloat16`, with the batch size and the check it already has for that format and with new controls. Its `float16` files are kept in a folder of their own and enter no result, and the paper says so. The model is not dropped for it. The clock of Section 5 still applies.

*Corrections and details*

- Section 3 says that the model answers without notes "if not even the best passage fits". Exactly, the passages are tried in the order of their BM25 rank. One that would exceed the room is skipped and the next one is tried. The chosen ones are shown in their original order under the title lines of their messages. There are no notes only if not a single passage fits.
- If two stores give the same evidence for a question, the prompts are identical. They are now scored once, so that equal evidence has equal scores (see the end of Section 11 for the one exception).
- The entry of 11:44 calls the 30 words the only change in the script. For the repeated run that no longer holds: the two new kinds of passages, the single scoring of identical prompts and the added results are changes too. We do not repeat the checks of batches, memory and number format. The longest prompts are those with the full text, and they stay the same. The comparison of the two number formats was made with the stores of Section 3 and with summaries of up to 40 words per message.

**Two points added at 12:21 EST, still before the repeated development run.** The two new kinds of passages count for the third point of rule 2 like every other store and asker: the lowest average probability on the four letters is taken over all of them. And identical prompts are scored once within the stage that asks about the stores, eight questions at a time. A question for which no passage fits has the same prompt as the control without notes, but the controls are scored in an earlier stage, so those two scores can still differ by rounding.

**A rented GPU, and the repeated development run starts again there (2026-12-23 13:28 EST, before any main question).** The repeated development run began at 12:30 on the Mac. At 12:45 the program hung
while it loaded Granite: two loading threads of the `safetensors` library waited for each other. We ended that step, which had saved nothing, and it ran again. By 13:17 both controls of all three models were
finished. On 113 questions the models were right in 0.0%, 0.9% and 0.0% of the cases without notes, and in 97.3%, 97.3% and 98.2% with the owner's full text (Qwen3.5-4B, Granite-4.2-8B, Qwen3.5-9B). The
lowest probability on the four letters was 0.999. So the controls gave no reason to change the prompt. We have seen no other accuracy from this run.

We can now rent an NVIDIA GPU with 80 GB of memory (we plan to use an A100 and will record the card we got). It should finish the main run in hours, where the Mac needs about two days. From here on everything runs there:

- **What changes.** The machine, the size of the batches (up to 56 prompts and 32,000 tokens, on the Mac 8 prompts and 24,000 or 12,000 tokens; rows are
  saved after every 56 question sets, in the main run after every 274, instead of every 8, so that batches can fill up), and the order of the models. The three models run at the same time. Each of
  them goes through the three steps of Section 5 and then through the threads. We look at no result before every model has finished step 3 or the clock has run out.
- **What stays.** The script (SHA-256 `50cd0c4b...`), the model revisions, PyTorch 2.16.0 and Transformers 5.27.1, `float16` for all three models (we do not choose the format again), the sample, the prompts, the
  stores, the tests, their verdicts and the stopping rule. Transformers can replace parts of a model by compiled kernels that it downloads for NVIDIA cards. We switch this off, so that the same PyTorch code runs as on the Mac.
- **Batch check.** Rule 1 of Section 6 is applied again to every model, with the new batches on the new card. If the batch changes more than one of the 24 letters, we try 8 prompts, and after that the model gets one prompt at a time.
- **First try of the check.** We began with 64,000 tokens. At 13:33 the check of Qwen3.5-9B ran out of memory, because the three models together needed more than the 80 GB of the card. We
  stopped the other two checks before they had written a result, and all three started again with 32,000 tokens.
- **Development run.** It starts again from nothing on the rented card, with the same script, because it has to test what the main run will use. We stop the run on the Mac and keep its files in a folder of their
  own. The rules of Section 6 are applied to the run on the rented card. Rule 3 allows no second change of the length.
- **If `float16` fails later**, the rule of 12:11 holds, with a new `bfloat16` check on this card.
- **Batches and order of the main run (added at 13:49 EST from run times alone, while the development run was still writing notes).** In the main run the models take turns, each with the card
  to itself, in the order of Section 5. A step that writes one token for each of 56 notes takes less than twice as long as a step for a single note (85 against 52 milliseconds for Qwen3.5-4B), so larger batches save
  time, and one model alone leaves room for them: up to 96 prompts and 128,000 tokens. Rule 1 of Section 6 is applied to these batches as well, before the main run. A model whose batch changes more than one
  of the 24 letters, or that runs out of memory, keeps the batches of the development run.
- **Privacy.** The sample is copied to the rented machine for these runs only, and the machine is deleted afterwards.

**After the repeated development run (2026-12-23 14:02 EST, before any main question).** The run on the rented card ended at 13:52. Numbers for the three models are in the order Qwen3.5-4B, Granite-4.2-8B, Qwen3.5-9B.

- **Card.** NVIDIA A100-SXM4-80GB, driver 595.112.07, with PyTorch 2.16.0 for CUDA 13.2, Transformers 5.27.1 and Python 3.13.18.
- **Rule 1, batches.** In the check of the development run (56 prompts, 32,000 tokens) the batch changed none of the 24 letters in any model, and 0, 1 and 1 of the six notes. The check with the batches of the main run
  (96 prompts, 128,000 tokens) gave the same counts for letters and notes. So all three models use 96 prompts and 128,000 tokens in the main run. With filler text, the largest shapes that these batches take
  (37 notes with prompts of 3,315 tokens, 16 with 7,500) needed 52.3 of the card's 80 GiB with Qwen3.5-9B.
- **Correction of the entry of 13:49.** The check shows that taking turns saves little time, if any. With 96 rows a step took 105, 78 and 118 milliseconds, including the reading of the prompts, and with one row 50, 35
  and 50. We keep the order of Section 5 all the same, because every model then has the memory of the card to itself.
- **Rule 2, prompt.** On 113 questions the models were right in 0.0%, 0.9% and 0.0% of the cases without notes, and in 97.3%, 97.3% and 98.2% with the owner's full text. The lowest average probability of the four letters
  in any store was 0.999, 0.999 and 0.998. The prompt stays.
- **Rule 3, length.** The limit cut off 1.8%, 53.1% and 1.8% of 113 joint summaries, 0.6%, 28.8% and 0.0% of 469 per-message summaries, and 3.3%, 38.3% and 1.7% of 60 same-audience summaries. Granite-4.2-8B is above the
  10% of the rule. The rule allows one change, and we made it after the first development run, so nothing changes now. The paper reports these shares for the main run, together with the comparisons without such sets.
- **What we saw.** No other accuracy from this run. The analysis code ran once on its rows, to test that the code of the paper can read a real result file. It printed names of fields and no values.
- **Frozen for the main run:** `exp4_email_qa.py` 50cd0c4bb55fbca98ac8c925251fbee3a783565e536aad819194f49dcbd1b33c, `bm25.py` 7c881218131457aa5d511cb364dc27b1702865f0593baaa3628e51a8b26c7bee,
  `items.jsonl` 2a59f90cfc9480126551404117cb48272bb12826937ed4b1c76d8e99e50a4edb. The main run starts once this plan and the scripts have their time stamp.


**After the main run (2026-12-23 17:30 EST).** The main run took place on the rented card from 14:02 to 17:21 EST. All three models finished all 1,096 sets and all 274 threads. No step failed, none ran out of memory, and none had to change its number format, its batches or its prompt.

- **First look.** The first accuracy of the main run was read at 17:25, after the last answer of the last model. The controls and the analysis ran on the Mac, with the frozen script and the frozen sample. All three models pass both controls of Section 9.
- **Emails on the rented machine.** We compared all files with the copy on the Mac by checksum and then deleted them there, at 17:25.
- **Limits.** 2.6%, 55.2% and 4.4% of the joint summaries reached their limit. Section 7 therefore gives the comparisons without these sets as well.
- **Written after we had seen the results.** (1) The abstract, the introduction and the conclusion add "but not in threads" to the owner's gain from passages, because passages score lower than the joint summary in threads with all three models (one planned test
  shows a loss, two stay open). The rules fixed before the results asked for the thread results in the section only. (2) The section explains this for the two Qwen models by the short room, with the planned comparison that uses a fixed room. (3) The section
  says that splitting alone does not explain the owner's gain, because per-message summaries score below the joint summary (T3), and that passages differ from summaries in two ways that we did not test separately. (4) The sentences on wrong answers and on the
  length limit are shorter, with the same content. (5) To stay within eight pages, the first two of the cuts that we had listed before the results were made (`clp_mail_sentences_before_results.md`, entry of 12:47): a sentence of the conclusion on threads and repositories, and the example of Microsoft's code owners.

**After an independent review of the draft (2026-12-23 18:14 EST).** A reviewer compared the draft with this plan, the frozen script and the six summaries of the main run. The reviewer found no wrong number and asked for more careful sentences. No run, test or number changed. The text now differs from
the sentences drafted before the results, and from the entry above, in these points:

- **Budgets.** The passages of T1 and T2 may be as long as the joint summary, and that length depends on messages the colleague may not read. The section now calls this a comparison for research and names the fixed budget of 200 tokens (called a "fixed room" in this plan) as the one a real system could use. The abstract, the
  introduction and the conclusion give both.
- **Threads.** "But not in threads" is gone. The text now says that one of three models shows a clear loss (Qwen3.5-9B) and that two tests stay open, with their adjusted p-values. T1 is given for threads as paired differences. A new table in the appendix holds T1 to T3 for threads.
- **Why threads differ.** "The room is the reason" is gone. The section says that both Qwen results depended strongly on the budget, and gives the comparison with 200 tokens.
- **Why the owner gains.** The section reports T3 as a result ("summarizing each message separately did worse") and no longer draws a conclusion about splitting from it.
- **Wrong answers.** The section gives the counts of the owner's wrong answers for passages and the joint summary in place of the ranges.
- **Length limit.** The appendix also gives T2 for the sets whose joint summary did reach its limit.
- **Disclosures.** The appendix now names the early stop of the first development run, the results added between the two development runs, the first names that were left in the masked examples, the six development sets that share a message with the main run, how answers were filtered, and that the emails were copied to the rented machine and deleted there.
- **Page limit.** To stay within eight pages, two more of the cuts listed before the results were made (the numbers on how far back a same-audience entry reaches, now only in a table, and the pointers to two appendices). The paragraph on side channels moved to an appendix.

**After a check of these changes (2026-12-23 19:54 EST).** A second reviewer compared only the changed sentences with the script and the six summaries, and found no wrong number. In four places the text said "passages" where only those of T1 and T2 were meant, which may be as long as the joint summary. These places now say "at the matched length": the setup and the first result of the section, the caption of the table on the length of the notes, and the paragraph on summaries that reached their limit. No claim, run, test or number changed.

**After reviews of the whole paper (2026-12-24 17:44 EST).** Several readers went through the finished paper, some of them without knowing the project. They were LLM agents, like the reviewers in the entries above. No run, test or number of the mail questions changed. The text about these questions now differs from the entries above in these points:

- **Abstract, introduction and conclusion.** They give the colleague's share only for the fixed budget of 200 tokens, the lower of the two, and no longer also for the matched length. For the joint summary they say "about 1%" in place of 0.6% to 1.1%. The section still gives the exact shares and both budgets. The conclusion no longer gives the 37.7 to 43.3 points of the owner's gain, which the abstract and the introduction still do. The abstract and the conclusion now speak of storing the original text per source. They used to say "evidence", which could also mean per-message summaries.
- **T3 and T4 outside the section.** The introduction and the conclusion now also say that per-message summaries score below the joint summary. The conclusion also says how much mail merging by audience covers and what it costs the owner. The drafts kept these results in the section.
- **Ranges.** For T2 and T3 the section gives the range over the three models, and the table gives each model. "Summarizing each message separately did worse" became "Per-message summaries score below the joint summary on all three".
- **Length limit.** The section names Granite-4.2-8B first, because most of the summaries at their limit are from this model. It now also gives T2 for the threads whose joint summary by Granite-4.2-8B did not reach its limit, as the rule for more than 10% asks. The appendix adds that without the sets at the limit the interval of this model for T4 no longer excludes a loss of five points.
- **Threads.** "Stay open" became "inconclusive". The abstract, the introduction and the opening of the section now name the two inconclusive tests next to the clear loss, as the results and the conclusion already did. The section adds the verdicts on per-message summaries (T3) in threads. The average length of the joint summaries of threads moved to the appendix.
- **Without the option to decline.** The section now gives the colleague's shares when we ignore this option, for the joint summary, without notes and for the fixed budget. Before, only the appendix gave them.
- **Same-audience summaries.** The section now says that both losses are largest in the 356 sets whose entry holds only the message in question.
- **Figure.** The figure with the answers now shows the passages with the fixed budget as well. It no longer shows the models without notes, whose shares are in the text and in a table.
- **Wrong answers.** The section says "at most 19 of 1,096". The six counts moved to the appendix.
- **Setup.** The section now says what each asker is given, that the mailbox is not searched, and that the fixed budget was added before the main run.
- **Appendix.** It now gives the adjusted p-values of the nine tests on recent mail. It says what a correction over all three models at once would change, which we calculated from the results: no verdict on recent mail, while two of the three losses on threads would remain (passages with Qwen3.5-9B and per-message summaries with Granite-4.2-8B). It says that per-message and same-audience summaries are shorter than the joint summary and that we did not test how much of their lower scores this explains. It also gives the share of Granite's joint summaries that still reached the limit in the repeated development run, 53.1%, as rule 3 of Section 6 asks.
