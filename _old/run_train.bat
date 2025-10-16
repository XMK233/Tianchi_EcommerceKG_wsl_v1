@echo off
REM Windows下的训练启动脚本

echo Starting DeepSpeed training...
deepspeed train.py --deepspeed --deepspeed_config ds_config.json --epochs 10

echo Training completed!
pause