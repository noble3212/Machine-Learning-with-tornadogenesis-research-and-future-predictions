@echo off
rem Sequential multi-channel npz builds (resumable: existing files skipped).
cd /d "%~dp0"
python dataset_build.py --radar KTLX --date 20130520 --moments REF VEL SW ZDR RHO --suffix _mc > ..\..\logs\mc_build_ktlx.log 2>&1
python dataset_build.py --radar KDMX --date 20240521 --moments REF VEL SW ZDR RHO --suffix _mc > ..\..\logs\mc_build_kdmx.log 2>&1
echo DONE >> ..\..\logs\mc_build_kdmx.log