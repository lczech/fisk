# Parallel plot jobs of plot_run.sh, plot_summaries.sh and plot_manuscript.sh, sourced by them after
# log.sh.
#
# Every plot invocation is independent (own CSV, own --out path, no shared state), so they run
# concurrently, capped at MAX_JOBS, instead of one at a time. run_job backgrounds a call and notes
# it if it fails. A bare "wait" blocks until all calls so far have finished, such as before the
# SVG -> PDF conversion of their plots; finish_jobs does the same, and then stops the script if any
# call has failed, naming them. A bare "wait" does not report failed calls, so the scripts end with
# finish_jobs.

# nproc is GNU-only (missing on macOS); getconf covers macOS/BSD.
MAX_JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

# The failed calls, one line each; appends of short lines from parallel jobs do not interleave.
JOBS_FAILED="$(mktemp)"
trap 'rm -f "$JOBS_FAILED"' EXIT

# Block until a job slot frees up. "wait -n" needs bash >= 4.3; the stock
# macOS bash (3.2) lacks it, so there we drain the whole batch instead.
wait_any() {
  if (( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3) )); then
    wait -n
  else
    wait
  fi
}

# Run the given command in the background, once a job slot is free. The job itself always
# succeeds, so that "wait -n" does not stop the script under set -e in the middle of a run; a failed
# command is noted for finish_jobs instead.
run_job() {
  while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
    wait_any
  done
  { "$@" || printf '%s\n' "$*" >> "$JOBS_FAILED"; } &
}

# Wait for all jobs, and stop with an error if any of them has failed.
finish_jobs() {
  wait
  if [[ -s "$JOBS_FAILED" ]]; then
    error "$(wc -l < "$JOBS_FAILED" | tr -d ' ') plot calls failed:"
    sed 's/^/  /' "$JOBS_FAILED" >&2
    exit 1
  fi
}
