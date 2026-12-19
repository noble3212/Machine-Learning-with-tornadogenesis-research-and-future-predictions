@echo off
cd /d "%~dp0"
python phase2_dataset.py --events KTLX20130520 KDMX20240521 --mc > ..\..\logs\phase2_mc.log 2>&1
echo DONE >> ..\..\logs\phase2_mc.log
