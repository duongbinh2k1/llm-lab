#!/usr/bin/env bash
# Usage: summarize.sh LOG_DIR
# For every *.log file directly in LOG_DIR, sorted by name, print one line:
#   <file name> TAB <number of lines with a loss= field> TAB <smallest loss, or NA>

log_dir=$1

if [ ! -d $log_dir ]; then
    echo "summarize.sh: no such directory: $log_dir"
fi

for f in $(ls $log_dir | grep '\.log$'); do
    count=$(grep -cE '(^|[[:space:]])loss=' $log_dir/$f)
    best=$(awk '{
        for (i = 1; i <= NF; i++)
            if ($i ~ /^loss=/) {
                v = substr($i, 6) + 0
                if (n == 0 || v < best) best = v
                n++
            }
    } END { if (n) print best; else print "NA" }' $log_dir/$f)
    printf '%s\t%s\t%s\n' $f $count $best
done
