#!/usr/bin/env bash
# Usage: summarize.sh LOG_DIR
# For every *.log file directly in LOG_DIR, sorted by name, print one line:
#   <file name> TAB <number of lines with a loss= field> TAB <smallest loss, or NA>
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: summarize.sh LOG_DIR" >&2
    exit 2
fi
log_dir="$1"

if [[ ! -d "$log_dir" ]]; then
    echo "summarize.sh: no such directory: $log_dir" >&2
    exit 1
fi

for path in "$log_dir"/*.log; do
    [[ -f "$path" ]] || continue # no match leaves the pattern itself; skip directories too
    count=$(grep -cE '(^|[[:space:]])loss=' "$path" || true) # grep exits 1 when nothing matches
    best=$(awk '{
        for (i = 1; i <= NF; i++)
            if ($i ~ /^loss=/) {
                v = substr($i, 6) + 0
                if (n == 0 || v < best) best = v
                n++
            }
    } END { if (n) print best; else print "NA" }' "$path")
    printf '%s\t%s\t%s\n' "${path##*/}" "$count" "$best"
done
