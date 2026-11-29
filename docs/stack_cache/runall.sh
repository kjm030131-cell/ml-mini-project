#!/bin/sh
# 사용: runall.sh proj "m1 m2 ..."  (2개씩 병렬)
proj=$1; shift
set -- $@
while [ $# -gt 0 ]; do
  a=$1; shift; b=$1; [ $# -gt 0 ] && shift
  python3 /home/claude/st/oof.py $proj $a >> log_$proj.txt 2>&1 &
  [ -n "$b" ] && python3 /home/claude/st/oof.py $proj $b >> log_$proj.txt 2>&1 &
  wait; b=""
done
echo ALLDONE >> log_$proj.txt
