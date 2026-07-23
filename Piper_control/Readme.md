python restore_start_joints.py  恢复到一个设定的初始状态

开始执行Pi0.5的推理和运动
python pi05_piper_sdk_runner.py   --pika-port /dev/ttyUSB0   --third-serial 335122270819   --wrist-serial 260322278293   --camera-fps 30   --camera-timeout-ms 30000   --camera-warmup-frames 1   --chunk-steps 3   --enable-motion
