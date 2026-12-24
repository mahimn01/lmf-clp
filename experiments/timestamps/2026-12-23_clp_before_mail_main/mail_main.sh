#!/bin/bash
# The main run of the e-mail question experiment (LMF-CLP) on the rented machine: one model after the other, each with the card to itself.
#
# WHY one at a time: every written word costs a program about the same time, however many notes it writes at once, because one
#   processor core sets the pace. The memory for one model alone allows batches four times as large, so fewer words are waited for.
# HOW TO RUN (after the development run has ended):  setsid nohup bash mail_main.sh SHA256 < /dev/null > /dev/null 2>&1 &
#   1. The batch check of the plan with the batches of the main run. A model that does not pass it, or runs out of memory, keeps
#      the batches of the development run, which have passed theirs.
#   2. It waits for the file done/frozen, which is made by hand once the plan and the script have their time stamp.
#   3. The order of Section 5 of the plan: both controls for all eight rounds and every model, then notes and answers for rounds
#      1 to 4, then for rounds 5 to 8, then the threads. A model that does not pass the controls takes no further part.
#   SHA256 is the checksum of the script that may run. Without a match nothing starts.
# WHAT IT CHANGES: rows and notes go to mail/. Starts and exit codes go to logs/lane_main.log. Everything the program prints goes
#   to logs/out_main_MODEL.log, which holds shares of right answers, so nobody opens it before the run is over. Saved rows are
#   kept, and a run that is started again goes on where it stopped.
set -u
cd /root/work && source env.sh
SHA=$1 MAIL=/root/work/mail LOG=/root/work/logs/lane_main.log PY=/root/work/venv/bin/python
MODELS=(Qwen3.5-4B Granite-4.2-8B Qwen3.5-9B)

say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
step() { # MODEL, then the rest of the command
  local model=$1; shift
  say "start: $model $*"
  "$PY" experiments/exp4_email_qa.py "$1" --model "$model" --work "$MAIL" "${@:2}" >> "/root/work/logs/out_main_$model.log" 2>&1; local code=$?
  say "exit $code after: $model $*"
  return $code
}
# Rows are saved after every 274 sets (two rounds), so that batches can fill up
run() { step "$1" run --device cuda --split main --chunk 274 "${@:2}"; }
each() { # runs the given stages for every model that is still in; a model whose program fails drops out and is reported
  local left=() model stage
  for model in "${MODELS[@]}"; do
    for stage in $1; do run "$model" --stage "$stage" "${@:2}" || { say "INCOMPLETE: $model $*"; continue 2; }; done
    left+=("$model")
  done
  MODELS=("${left[@]}")
}

cd lmf-clp && export PYTHONPATH=src:experiments
found=$(sha256sum experiments/exp4_email_qa.py | cut -d' ' -f1)
[ "$found" = "$SHA" ] || { say "INCOMPLETE: the script is $found, not $SHA"; exit 1; }

for model in "${MODELS[@]}"; do
  [ -e "$MAIL/tried96_$model.json" ] && continue
  if step "$model" check --device cuda --most 96 --room 128000 --form float16 && ! grep -q '"prompts_per_batch": 1,' "$MAIL/check_$model.json"; then
    cp "$MAIL/check_$model.json" "$MAIL/tried96_$model.json"
  else
    say "$model keeps the batches of the development run"
    cp "$MAIL/check_$model.json" "$MAIL/tried96_$model.json" && cp "$MAIL/tried56_$model.json" "$MAIL/check_$model.json"
  fi
done
say "the batch checks are done, waiting for the time stamp"
until [ -e /root/work/done/frozen ]; do sleep 1; done

each gates
passed=()
for model in "${MODELS[@]}"; do
  step "$model" controls
  if grep -q '"usable_as_evidence": true' "experiments/results/exp4_email_qa_${model}_main_controls.json"; then passed+=("$model"); else say "$model did not pass the controls"; fi
done
MODELS=("${passed[@]}")
for sets in 4 8; do each "notes answers" --sets $sets; say "rounds 1 to $sets are finished for: ${MODELS[*]}"; done
each "gates notes answers" --kind thread
say "lane finished: ${MODELS[*]}"
