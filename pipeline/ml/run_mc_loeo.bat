@echo off
rem 3-event leave-one-event-out segmentation validation (Phase 2).
cd /d "%~dp0"
python mc_loeo.py --variants refvel,refvelzrhrho --seeds 0 --epochs 30 > ..\..\logs\mc_loeo.log 2>&1
echo DONE >> ..\..\logs\mc_loeo.log