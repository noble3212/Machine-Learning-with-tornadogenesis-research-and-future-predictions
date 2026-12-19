@echo off
rem Multi-channel npz build for third event (resumable: existing files skipped).
cd /d "%~dp0"
python dataset_build.py --radar KDMX --date 20230331 --moments REF VEL SW ZDR RHO --suffix _mc > ..\..\logs\mc_build_kdmx_20230331.log 2>&1
echo DONE >> ..\..\logs\mc_build_kdmx_20230331.log