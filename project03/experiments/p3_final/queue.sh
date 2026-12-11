#!/bin/bash
# 사용: queue.sh jobsfile  (한 줄 "name seed", 2개 병렬)
cd /home/claude/p3f
cat $1 | xargs -P 2 -L 1 sh -c 'python3 oof1.py $0 $1 >> log_screen.txt 2>&1'
echo QDONE >> log_screen.txt
