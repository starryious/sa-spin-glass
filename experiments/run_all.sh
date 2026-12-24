#!/bin/bash
# Run every experiment in sequence (each uses all cores; do not run two at
# once).  After each one, commit and push its results so that nothing is
# lost if the machine goes away.  Logs: results/<name>.log.
cd "$(dirname "$0")"
REPO=$(cd .. && pwd)
checkpoint () {
  git -C "$REPO" add results/
  git -C "$REPO" commit -q -m "Add results of $1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01P2nhs2QeotZWzi8Fut225S" || return 0
  for d in 2 4 8 16; do
    git -C "$REPO" -c push.negotiate=true push -q origin HEAD 2>/dev/null && return 0
    sleep $d
  done
}
for e in ${@:-e1_asymptotics e0_landscape e2_fixed_budget e4_tempering_exact e3_learned_schedule e7_robustness e5_large_N e6_compare e6b_quench_baseline}; do
  echo "=== $e start $(date +%T)" >> ../results/pipeline.log
  python3 $e.py > ../results/$e.log 2>&1
  echo "=== $e done $(date +%T) exit=$?" >> ../results/pipeline.log
  checkpoint "$e"
done
