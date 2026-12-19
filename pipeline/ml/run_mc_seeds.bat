@echo off
cd /d "%~dp0"
python mc_experiment.py --variants refvelzrhrho,refvel,refvelsw,full --seeds 0,1,2 --skip-done > ..\..\logs\mc_seeds.log 2>&1
echo DONE >> ..\..\logs\mc_seeds.log
