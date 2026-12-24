# Plan: do other popular repositories lose readers the way vllm does?

**Written:** 2026-12-22 23:27 EST, before any pull request of this sample was fetched. The list of repositories and their CODEOWNERS files had been saved (22 December, 23:02 to 23:05 EST) and counted for eligibility. Nothing else was known about the 42 repositories other than `vllm` and `airflow`.

**Status:** post hoc. Experiment 1 had already shown a large loss in `vllm` (45.0% of pull requests) and small ones in five other repositories (at most 6.0%). Those six were chosen by hand and no reason for the choice was recorded. This sample asks whether `vllm` is an isolated case, using repositories chosen by a rule.

## 1. Which repositories

1. **List.** The 1,000 repositories GitHub returns for `stars:>5000 sort:stars-desc`, saved with their CODEOWNERS text in `data/repository_sample_frame.jsonl.gz` (sha256 of the uncompressed file: `2567771d63c99901bb1bfd365199b63d26202e136d27d40795c5967e8aae9c27`).
2. **CODEOWNERS file.** The first one present in `.github/`, the root or `docs/`, as GitHub does. Patterns GitHub does not support (`!`, `[ ]`) are skipped. A rule without an owner takes its files away from earlier rules.
3. **Eligible** if the repository is not archived, the file names at least 5 different people (not bots), and at least 80% of the rules with an owner name only people. The members of a team are not public, so rules naming teams or email addresses tell us nothing about who reads.
4. This leaves 44 of 1,000: 32 are archived, 238 of the rest have a CODEOWNERS file, and 76 of those name no person. We do not require different rosters inside a file (2 of the 44 have only one).

## 2. Which pull requests

1. The 300 most recently opened pull requests that have been merged and were opened before 2026-12-23 00:00 UTC, with at most 40 files each.
2. Authors must be people: GitHub's author type is `User` and the name does not look like a bot's.
3. For each file, the last matching rule decides. A file stays if that rule names only people and at least one of them is not the author. The rest are left out, because we do not know their readers or because merging cannot take a reader away from them. We keep the first 15 files by path.
4. A pull request counts if at least two files stay. A repository counts if at least 30 of its pull requests do.
5. The rules are those of 22 December, although the pull requests were merged earlier.

## 3. Measures

- **Main:** the share of a repository's pull requests for which nobody except the author reviews every file. Each repository counts once. We report the mean over repositories with a 95% bootstrap over repositories (10,000 draws, seed 20261224), the median, the quartiles, and how many repositories are at 0% and above 10%, 25% and 50%.
- **Also:** the same share for `k` = 2, 3 and 5 files (all subsets, or 300 random ones, as in Experiment 1; a repository counts if 30 pull requests have `k` files); the share of the smallest file's readers who can still read the joint note; and the main share among pull requests whose files have at least two different rosters (repositories with at least 10 such pull requests).

## 4. Checks we will report whatever they show

1. Without `vllm` and `airflow`, whose earlier results were known.
2. Keeping files that only the author reviews.
3. Counting only owners GitHub accepts. GitHub lists owners it ignores because the account does not exist or cannot write to the repository.
4. Only repositories with at least two different rosters in the file.
5. Only repositories that name at least 10 people.
6. The six repositories of Experiment 1 under the reading of Section 2.3, to compare like with like.

## 5. How the result will be described

- If the mean without `vllm` and `airflow` is at least 10%, the paper will say that `vllm` is not an isolated case.
- If the upper end of its interval is below 10%, the paper will say that losses like those in `vllm` are rare.
- Otherwise it will give the numbers and neither statement.

The paper reports the sample in its main text either way, and any change to this plan is listed below with its reason.

## 6. Code

`exp1c_repository_sample.py` (sha256 `faefe3857628f12caa50f9f2911db531edfb009bcf83984da439f1aee49a7249`), `exp1b_fixed_k_replay.py` (`788ce2cc0cb3676140192dc28701d53dc61b878c0f928c16472baec23bd1789a`), `exp1_codeowners_trace.py` (`3f903d97f3baf1ab12bee0cbdf3c40df569b15893c1045daa285780ca3c9b55f`). It was tested on invented repositories only (`tests/test_repository_sample.py`).

## 7. Changes after fetching

No rule, measure or check changed.

Display only, decided on 22 December 2026 after seeing the results: for a repository whose share is zero, the figure and the
table show the exact 95% interval, from 0 to 1 - 0.025^(1/n). A bootstrap of a count of zero has no width. The saved result file
keeps the bootstrap intervals.
