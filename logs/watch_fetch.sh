#!/bin/bash
cd "C:/Users/user3/.lmstudio/apps/bionic/projects/d49037d8-47f4-5808-9028-c707de117f8f/workspace/severe-storm-project/pipeline/fetch"
for round in $(seq 1 40); do
  echo "### round $round $(date -u +%H:%M:%S)"
  python fetch_nexrad.py --event 2011-04-28_day2 --max-files 400 --list-tries 3 2>&1 | tail -2
  python fetch_nexrad.py --event 2013-05-20_moore_ef5 --radar KTLX --max-files 400 --list-tries 3 2>&1 | tail -2
  python fetch_nexrad.py --event 2024-05-21_greenfield_ia --radar KDMX --max-files 400 --list-tries 3 2>&1 | tail -2
  n=$(ls ../store/radar/KOHX 2>/dev/null | grep -c 20110428)
  m=$(ls ../store/radar/KTLX 2>/dev/null | wc -l)
  k=$(ls ../store/radar/KDMX 2>/dev/null | wc -l)
  echo "### counts KOHX28=$n KTLX=$m KDMX=$k"
  if [ "$n" -ge 200 ] && [ "$m" -ge 150 ]; then echo "### GOT ENOUGH"; break; fi
  sleep 120
done
