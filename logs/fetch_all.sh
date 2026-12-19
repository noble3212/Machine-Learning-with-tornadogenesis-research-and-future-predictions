#!/bin/bash
cd "C:/Users/user3/.lmstudio/apps/bionic/projects/d49037d8-47f4-5808-9028-c707de117f8f/workspace/severe-storm-project/pipeline/fetch"
echo "=== KOHX 2011-04-28 day2 ==="; python fetch_nexrad.py --event 2011-04-28_day2 --probe --max-files 400 2>&1
echo "=== KTLX 2013-05-20 moore ==="; python fetch_nexrad.py --event 2013-05-20_moore_ef5 --radar KTLX --probe --max-files 400 2>&1
echo "=== KDMX 2024-05-21 greenfield ==="; python fetch_nexrad.py --event 2024-05-21_greenfield_ia --radar KDMX --probe --max-files 400 2>&1
echo "=== ALL DONE ==="
