@echo off
cd /d "%~dp0"
python mc_experiment.py --epochs 30 > ..\..\logs\mc_train.log 2>&1
echo DONE >> ..\..\logs\mc_train.log
