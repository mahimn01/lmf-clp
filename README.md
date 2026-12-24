# When Does Multi-Source Agent Memory Collapse?

Code, data, plans and results for the paper *When Does Multi-Source Agent Memory Collapse? Evidence from Code Ownership, Email, and Question Answering*. [Read the PDF](paper/main_preprint.pdf).

An AI assistant that serves several people can merge several sources, such as five emails, into one memory entry. Under strict access control, only someone who may read every one of those sources may read the entry. When that leaves nobody but the assistant's owner, we say the entry has collapsed. The paper measures how often this happens in real mailboxes and code repositories. It also tests what changes when evidence is stored per source and access is checked at question time.

## Main results

### How often only the owner is left

| Merged into one entry | Only the owner may read it |
|---|---:|
| Five consecutive messages, Enron | 94.7% |
| Five consecutive messages, a European research institution | 79.5% |
| The messages of a thread, Enron | 29.1% |
| Several files of a pull request, 31 popular GitHub repositories | 20.0% |

The shares are averages over mailboxes and over repositories. For email, the recorded senders and recipients count as readers. For code, the readers are the people assigned to review each file, and the owner is the author of the pull request. Repositories differ a lot: the share is zero in 5 of the 31 and above 25% in 10.

### What a colleague can still answer

We asked 1,096 questions about sets of five Enron messages. Each was asked twice, once as the owner of the mailbox and once as a colleague who had sent or received the message in question.

| The answer is based on | Colleague gets it right |
|---|---:|
| One joint summary of the five messages | 0.6 to 1.1% |
| Passages stored per message, at most as long as the joint summary | 75.5 to 88.4% |
| Passages stored per message, fixed budget of 200 tokens | 64.7 to 72.0% |

The ranges cover Qwen3.5-4B, Granite-4.2-8B and Qwen3.5-9B. The joint summary scores near zero because only 1.6% of the colleagues may read it. On these sets, the owner gains too: passages of at most the summary's length score 37.7 to 43.3 points higher than the summary. Short summaries stored per message do not help the owner: they score 9.7 to 12.5 points below the joint summary. In email threads, one of the three models does clearly worse with passages, and the tests of the other two are inconclusive.

### Specifications and news

The evidence here is thinner. Retrieval from single files scores above a joint summary in all 16 comparisons as graded, and in 14 under a more lenient grading. Of the 16 gains, 9 are significant question by question, but none once related questions are grouped and the 16 tests are corrected for. On news, retrieval also tends to give more wrong answers.

## What the numbers leave open

- Real access lists may differ from the senders, recipients and reviewers we use. A review roster says who approves a file, not who may read it.
- A language model wrote the mail questions, each about a single message, and that favors storage per message. The colleague is simulated.
- The length of the matched passages depends on messages the colleague may not read, so a real system needs a fixed budget like the one of 200 tokens.
- We fixed the rules of the email study, the repository sample and the mail questions in written plans before computing their results. The other analyses are exploratory unless the paper says otherwise.

## Check the numbers

You need Python 3.12 or 3.13, but no GPU and no model download.

```bash
git clone https://github.com/mahimn01/lmf-clp
cd lmf-clp
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python experiments/exp1b_fixed_k_replay.py
python experiments/exp1c_repository_sample.py analyze
python experiments/export_v3_macros.py
python experiments/make_v3_figures.py
git status --short
```

The first script computes the six repositories we looked at in detail, the second the sample of 31. The other two write the numbers in the paper and its six figures. All four read the saved pull requests and results, and overwrite files that are already here. If `git status` lists nothing, everything came out the same. We used matplotlib 3.11.2, and another version may write slightly different figure files.

The email study starts from two public archives of 443 MB and 2 MB and takes a few minutes:

```bash
curl -O https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz
curl -O https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz
python experiments/exp3_email_audience.py --enron enron_mail_20150507.tar.gz --eu email-Eu-core-temporal.txt.gz
```

The tests need two more packages, the paper needs LaTeX:

```bash
pip install torch==2.16.0 transformers==5.27.1
pytest
cd paper && latexmk -pdf main_preprint.tex
```

The last command overwrites `main_preprint.pdf`, so `git status` lists that file afterwards.

## Where things are

| Path | What it holds |
|---|---|
| `paper/` | LaTeX source and PDF. `v3_metrics.tex` holds the numbers. |
| `experiments/results/` | Result files. The appendix "Plans, Changes and Files" of the paper says which file belongs to which result. |
| `experiments/data/` | Review rules and pull requests, saved from GitHub |
| `experiments/PREREG_*.md` | The plans, with dated additions |
| `experiments/timestamps/` | A signed public time stamp for the plan and scripts of the mail questions, made before their main run, with copies of the signed files |
| `src/lmf_clp/` | A prototype store that checks access when a question comes in |
| `tests/` | Tests |

The mail archives and the questions about them are not included. The result files hold only counts and averages from them, with no message text, names or addresses.

## Run the experiments again

| Part of the paper | Scripts in `experiments/` | Plan | What it needs |
|---|---|---|---|
| Code review, 31 repositories | `exp1c_repository_sample.py` | `PREREG_REPOSITORY_SAMPLE.md` | CPU. `fetch` reads the pull requests from GitHub again. |
| Code review, six repositories | `exp1b_fixed_k_replay.py` | none, exploratory | CPU |
| Email | `exp3_email_audience.py` | `PREREG_EMAIL_AUDIENCE.md` | CPU, the two archives above |
| Questions about mail | `exp4_email_qa.py`, `exp4b_number_format.py` | `PREREG_EMAIL_QA.md` | GPU (we rented an A100 with 80 GB), the Enron archive, the test split of [EnronQA](https://huggingface.co/datasets/MichaelR207/enron_qa_0922) |
| Specifications and news | `modal_lmf_clp_v3.py`, `modal_lmf_clp_v4_controls.py` | none, exploratory | An H100 rented from Modal, both JSON files of [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) in `experiments/data/multihop_rag/` |

The first lines of each `exp` script explain how to run it.

The other scripts, plans and results in `experiments/` come from earlier versions of this work, among them the pilot and the four rounds described in the paper's appendix. Two of the older scripts are still in use, because the current ones import `exp1_codeowners_trace.py` and `exp2_v2_overhaul_mlx.py`.

## License

MIT, see [LICENSE](LICENSE).
