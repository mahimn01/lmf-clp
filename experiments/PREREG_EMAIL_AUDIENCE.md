# Analysis Plan: Email Audiences (`PREREG_EMAIL_AUDIENCE`)

**Written:** 2026-12-22 15:48 EST, after both archives were downloaded and before any message was parsed.
**Status:** A local plan kept with the code. It was not deposited in a public registry.
**Script:** `experiments/exp3_email_audience.py` (CPU only, no language model).

## 1. Question

Code-review rosters say who approves a file, not who can read it. Email headers record who was actually sent each message.
If an assistant working for one person merges several messages into a joint memory entry, can anyone else reuse that entry when a reader must be entitled to every source?

Recipients are *observed readers*. They are not an access-control list: forwarding, delegation, shared folders and unexpanded mailing lists can all change who can read a message.

## 2. Data

| Corpus | Source | SHA-256 of the archive |
|---|---|---|
| Enron (7 May 2015 release) | `https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz` | `b3da1b3fe0369ec3140bb4fbce94702c33b7da810ec15d718b3fadf5cd748ca7` |
| EU research institution (`email-Eu-core-temporal`) | `https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz` | `f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6` |

Only aggregates are written to disk. No address, name, subject line or message text leaves the script, and mailboxes appear as anonymous indices.

## 3. Definitions

- **Audience** `Aud(m)`: the distinct addresses in From, To, Cc and Bcc of message `m`.
- **Owner** `u`: the person the assistant works for (the mailbox holder). The owner can always read their own mailbox, so every metric is about *other* readers, `Aud(m) \ {u}`.
- **Evidence set** `T`: the messages merged into one memory entry.

### Enron cleaning rules
1. Lower-case addresses and drop malformed ones.
2. **Owner addresses:** every From address that supplies at least 1% of the messages in the mailbox's sent folders (`sent`, `sent_items`, `_sent_mail`).
3. **Duplicates:** within a mailbox, keep one copy per (sender, date, normalized subject, body hash).
4. **Hidden audience:** drop a message from the main analysis when the owner is not among its listed addresses. It arrived through a list or a hidden copy, so its audience is unknown.
5. **List-like addresses:** an address that never sends mail anywhere in the corpus and appears on at least one hidden-audience message. Drop messages with a list-like address from the main analysis.
6. **Nobody to lose:** drop messages whose only listed address is the owner. They would make collapse trivial.

### EU cleaning rules
Edges with the same sender and the same second form one message. A mailbox holds every message its owner sent or received. Only internal members appear in this dataset, so external readers are invisible.

## 4. Units (fixed before results)

| Unit | Corpus | Rule |
|---|---|---|
| Thread | Enron | Same normalized subject (reply and forward prefixes removed, at least 5 characters) in one mailbox, consecutive messages at most 30 days apart, 2 to 15 messages |
| Topic folder | Enron | `k` consecutive messages in one folder the owner created. System folders are excluded |
| Recent mail | Enron, EU | `k` consecutive messages in one mailbox |

Windows do not overlap and use `k` = 2, 3, 5 and 10. The headline window is `k` = 5.

**System folders** (set after listing folder names and before parsing any message): any top-level folder name used by at least 30 of the 150 mailboxes (`inbox`, `sent_items`, `deleted_items`, `all_documents`, `discussion_threads`, `sent`, `notes_inbox`, `_sent_mail`, `calendar`, `contacts`, `personal`, `tasks`, `to_do`), plus `outbox` and `drafts`. A subfolder inside a system folder, such as `inbox/california`, counts as owner-created. Mailboxes with no message in a sent folder are dropped because their owner cannot be identified.

## 5. Metrics

1. **Owner-only share (headline):** share of evidence sets whose joint audience contains nobody except the owner.
2. **Retention (headline):** `|∩ Aud(m) \ {u}| / min |Aud(m) \ {u}|`, averaged over sets.
3. **Access kept:** of all (other reader, message) pairs in the sets, the share whose reader is also in the joint audience. Per-message storage keeps 100% by construction, so this is not a finding about per-message storage.
4. **Copies per message (secondary):** how many of the observed mailboxes hold the same message.

Each mailbox contributes its own mean, and the reported value is the mean over mailboxes, so a few heavy mailboxes cannot dominate. Intervals are 95% percentile bootstraps over mailboxes (10,000 draws, seed 20261222). Mailboxes need at least 10 evidence sets for a unit to count.

## 6. What would send this to the appendix

- Fewer than 50 mailboxes remain for a unit, or
- the headline share for a unit moves by more than 15 percentage points when messages dropped by rules 4 and 5 are put back (each list address counted as one reader).

## 7. Known limits, stated in advance

- "Nobody but the owner" can happen only because the owner is set aside. With the owner included, a set drawn from one mailbox always has a common reader.
- Threads favour overlap, because someone who replies has received the earlier message.
- The two organizations date from about 2000 to 2005 and are not modern document stores.

## 8. Exploratory additions

**Written:** 2026-12-22 16:50 EST, after the results for Sections 4 to 6 were known and before the numbers below were computed. They are labelled exploratory wherever they are reported. The planned results do not change.

1. **Group mail only.** Many messages may go to one other person only, so a set of such messages collapses unless they all go to the same person. We repeat every unit using only messages with at least two other readers.
2. **Threads against random sets of the same size.** Threads are shorter than the `k` = 5 windows, so a difference between them could come from size alone. For every thread we draw the same number of messages at random, without replacement, from the same mailbox (one draw per thread, seed 20261222) and compute the same metrics. If collapse depends mainly on whether sources share an audience, the random sets should collapse far more often than the threads.
3. **Descriptive counts:** other readers per message (mean, median, share with exactly one) and messages per thread (mean, median).
4. **Code ownership on the same footing.** For the pull requests of Experiment 1, a joint note over `k` files counts as *author-only* when nobody except the pull request's author is on every file's roster. We use the files Experiment 1 uses (at most 15 per pull request). For `k` = 2, 3, 5 and 10 we average over all `k`-file subsets of a pull request, or over 300 random subsets when there are more (seed 20261222). Intervals are 95% bootstraps over pull requests. A pull request counts only if it has at least `k` files, so the sample changes with `k`. A first look at the shares, without intervals, was taken before this section was written.

## 9. Later descriptive addition

**Written:** 2026-12-22 21:30 EST, after the numbers below had been seen. Descriptive only, and labelled exploratory in the paper.

- **Rosters within a pull request.** For the pull requests of Experiment 1 we report how often all files have the same roster and, when a pull request has at least two different rosters, the share of pairs of different rosters with at least one person in common (averaged over those pull requests). It was added to explain why `apache/airflow` keeps a common reviewer although it uses the same last-match rule as `vllm` and `envoy`.
- **More digits.** `exp3_email_audience.json` now stores six decimals instead of four. The three-message folder share is 66.249%, which had been rounded twice and printed as 66.3; it prints as 66.2. No other rule or value changed.

## 10. Merging by audience first

**Written:** 2026-12-22 21:48 EST, after every result above was known and before the numbers below were computed. Exploratory.

Sections 4 to 9 show what happens when an assistant merges without looking at audiences. Here the assistant looks first and merges only messages that went to **exactly the same other readers**. Such an entry keeps every reader by construction, so the open questions are how much of a mailbox can still be merged and how old the merged messages get.

1. **Rule.** Use the messages of the main analysis. Within a mailbox, split the time-ordered messages into streams with the same set of other readers, and cut each stream into groups of `k` consecutive messages, dropping any short remainder.
2. **Coverage.** The share of the mailbox's messages that end up in such a group, averaged over mailboxes, with the same bootstrap over mailboxes. To compare like with like, a mailbox counts if it is in the recent-mail row for the same `k` (at least 10 groups).
3. **Time span.** Days between the first and the last message of a group: the median within each mailbox, then the median over mailboxes, for these groups and for recent mail in the same mailboxes. Mailboxes with no same-audience group drop out of both medians, and we report how many remain.
4. **Code ownership.** For the pull requests of Experiment 1 we report the mean number of files and the mean number of distinct rosters per pull request. The second number is how many entries are needed if only files with the same roster are merged.

We will report the result whichever way it goes.

## 11. Uncertainty when mailboxes share mail

**Written:** 2026-12-22 23:38 EST, after every result above was known and after a rough estimate of the numbers below had been seen in a review of the draft. Exploratory. No earlier number or interval changes.

The planned intervals treat mailboxes as independent, but two mailboxes can hold the same message, and in the European archive every message lies in at least two. For threads and for five recent messages we report the usual standard error of the owner-only share and a second one that also counts how the deviations of two mailboxes move together whenever they hold at least one common message.

## 12. Merging by similar text

**Written:** 2026-12-23 01:53 EST, after every result above was known and before any of the numbers below, or the code for them, existed. Exploratory.

Memory systems usually merge items whose content is similar. So far we merge by thread, folder, time or audience, so a reader may ask whether similarity of content changes the picture. Only Enron has text.

- **Text:** the cleaned subject line and the body of each message in the main analysis, with quoted text. The From, To and Cc lines of the message itself are left out, because they name the audience.
- **Words:** runs of two or more letters or digits, in lower case. A word that occurs in only one message of the mailbox, or in more than half of them, is ignored.
- **Similarity:** cosine of TF-IDF vectors, with weight (1 + log count) x log(messages / messages with the word).
- **Groups of 2, 3, 5 and 10:** go through a mailbox in time order. Each message that is still free opens a group and takes its most similar free messages, wherever they are in time. Equal similarity goes to the earlier message. The last incomplete group is dropped.
- **Measures:** owner-only share, retention and access kept, with the same bootstrap and the same minimum of ten groups per mailbox.
- **One check, for groups of five:** only the quarter of a mailbox's groups with the highest mean similarity to the message that opened them. It shows what happens if a system merges only when the match is close.
- **Report:** the number for groups of five goes next to threads and folders in the text, whatever it is, and all sizes go into the table. Groups can span years, so this is a stand-in for a system that reorganizes a finished archive. TF-IDF is a stand-in for the embeddings that most systems use.

## 13. Topic folders and consecutive mail in the same mailboxes

**Written:** 2026-12-24 15:52 EST, after every result above was known and before the numbers below, or the code for them, existed. Exploratory.

The folder rows cover fewer mailboxes than the rows for consecutive mail (65 against 144 at five messages), because many owners made few folders. So the gap between the two rows could come from the mailboxes and not from the folders.

- **Rule.** For every group size, take the mailboxes of the folder row and compute the consecutive-mail row for exactly these mailboxes, with the same measures and bootstrap. We also report the mean difference per mailbox (folder minus consecutive) in the owner-only share, with a 95% bootstrap over mailboxes.
- **If the interval of the difference at five messages lies below zero,** the text says that folders lose readers less often within the same mailboxes and gives the consecutive share for them.
- **If it does not,** the text says that the lower folder share may only reflect which mailboxes have folders, and no longer says that merging by topic helps.
