python scripts/gello_get_offset.py

python scripts/robot_node.py --robot xarm_adm # xarm | xarm_wo_gripper | xarm_adm
python scripts/launch_camera_nodes.py 

python scripts/run_env.py --agent=gello # run_env.py | run_env_xhand.py | run_env_adm.py


##########################


python scripts/train.py --config-name=res_fm.yaml task=force_pick_baymax hydra.run.dir=bc_data/outputs training.debug=False training.device="cuda:0" exp_name="test" logging.mode=offline checkpoint.save_ckpt=True
python scripts/train.py --config-name=res_fm.yaml task=force_insert_bulb hydra.run.dir=bc_data/outputs training.debug=False training.device="cuda:0" exp_name="test" logging.mode=offline checkpoint.save_ckpt=True
python scripts/train.py --config-name=res_fm.yaml task=force_insert_bulbnog hydra.run.dir=bc_data/outputs training.debug=False training.device="cuda:0" exp_name="test" logging.mode=offline checkpoint.save_ckpt=True


python scripts/train.py --config-name=res_fm.yaml task=force_pretrain_bulb hydra.run.dir=bc_data/outputs training.debug=False training.device="cuda:0" exp_name="test" logging.mode=offline checkpoint.save_ckpt=True
python scripts/train.py --config-name=res_fm.yaml task=force_insert_bulbv0 hydra.run.dir=bc_data/outputs training.debug=False training.device="cuda:0" exp_name="test" logging.mode=offline checkpoint.save_ckpt=True
python scripts/train.py --config-name=res_fm.yaml task=force_wipe_v0 hydra.run.dir=bc_data/checkpoints/wipe_1k training.debug=False training.device="cuda:0" exp_name="test" logging.mode=offline checkpoint.save_ckpt=True
python scripts/train.py --config-name=res_fm.yaml task=force_wipe_v1 hydra.run.dir=bc_data/checkpoints/wipe_1k training.debug=False training.device="cuda:0" exp_name="test" logging.mode=offline checkpoint.save_ckpt=True


##########################

python scripts/run_env_adm.py --config-name=res_fm.yaml task=force_pick_baymax hydra.run.dir=bc_data/outputs training.device="cuda:0" 
python scripts/run_env_adm.py --config-name=res_fm.yaml task=force_insert_bulb hydra.run.dir=bc_data/outputs_bulb_400 training.device="cuda:0" 
python scripts/run_env_adm.py --config-name=res_fm.yaml task=force_insert_bulbnog hydra.run.dir=bc_data/bulbnog_50 training.device="cuda:0" 

python scripts/run_env_adm.py --config-name=res_fm.yaml task=force_insert_bulbv0 hydra.run.dir=bc_data/checkpoints/v0_500 training.device="cuda:0" 

python scripts/run_env_adm.py --config-name=res_fm.yaml task=force_wipe_v0 hydra.run.dir=bc_data/checkpoints/wipe_1k training.device="cuda:0" 

python scripts/run_env_adm.py --config-name=res_fm.yaml task=force_wipe_v1 hydra.run.dir=bc_data/checkpoints/wipe_1k training.device="cuda:0" 



                                