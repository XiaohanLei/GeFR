if __name__ == "__main__":
    import sys
    import os
    import pathlib

    print("current file path:", __file__)
    current_file = pathlib.Path(__file__).resolve()

    ROOT_DIR = str(current_file.parent.parent)
    print(ROOT_DIR)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import glob
import time
import os
from dataclasses import dataclass
from typing import Optional, Tuple
from hydra.utils import get_original_cwd

import numpy as np
import tyro
import hydra 
from omegaconf import DictConfig
import pathlib
import torch 
from omegaconf import OmegaConf

from real_env.env import AdmittanceEnv
from real_env.robots.robot import PrintRobot
from real_env.utils.launch_utils import instantiate_from_dict
from real_env.zmq_core.robot_node import ZMQClientRobot

OmegaConf.register_new_resolver("eval", eval, replace=True)


def print_color(*args, color=None, attrs=(), **kwargs):
    import termcolor

    if len(args) > 0:
        args = tuple(termcolor.colored(arg, color=color, attrs=attrs) for arg in args)
    print(*args, **kwargs)


@dataclass
class Args:
    agent: str = "gello" # gello | policy
    robot_port: int = 6001
    wrist_camera_port: int = 5001
    base_camera_port: int = 5000
    hostname: str = "127.0.0.1"
    robot_type: str = None  # only needed for quest agent or spacemouse agent
    hz: int = 20
    start_joints: Optional[Tuple[float, ...]] = None

    # gello_port: Optional[str] = 'COM9'
    gello_port: Optional[str] = '/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTAUTYW9-if00-port0'
    mock: bool = False
    use_save_interface: bool = True # True | False
    data_dir: str = "bc_data"
    bimanual: bool = False
    verbose: bool = False

    def __post_init__(self):
        if self.start_joints is not None:
            self.start_joints = np.array(self.start_joints)


def main(args, cfg: DictConfig) -> None:
    from real_env.constants import points_num
    cfg.task.shape_meta.obs.point_cloud.shape[0] = points_num

    if args.mock:
        robot_client = PrintRobot(8, dont_print=True)
        camera_clients = {}
    else:
        from real_env.zmq_core.camera_node import ZMQClientCamera
        camera_clients = {
            # you can optionally add camera nodes here for imitation learning purposes
            # "wrist": ZMQClientCamera(port=args.wrist_camera_port, host=args.hostname),
            "base": ZMQClientCamera(port=args.base_camera_port, host=args.hostname),
        }
        robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = AdmittanceEnv(robot_client, control_rate_hz=args.hz, camera_dict=camera_clients)

    agent_cfg = {}

    if args.agent == "gello":
        gello_port = args.gello_port
        if gello_port is None:
            usb_ports = glob.glob("/dev/serial/by-id/*")
            print(f"Found {len(usb_ports)} ports")
            if len(usb_ports) > 0:
                gello_port = usb_ports[0]
                print(f"using port {gello_port}")
            else:
                raise ValueError(
                    "No gello port found, please specify one or plug in gello"
                )
        agent_cfg = {
            "_target_": "real_env.agents.gello_agent.GelloAgent",
            "port": gello_port,
            "start_joints": args.start_joints,
            
        }
        if args.start_joints is None:
            reset_joints = np.deg2rad(
                [0, 0, 0, 90, 0, 90., 0, 0]
            )  # Change this to your own reset joints
        else:
            reset_joints = np.array(args.start_joints)
        print('reset joint: ', reset_joints)
        curr_joints = env.get_obs()["joint_positions"] # 8
        if reset_joints.shape == curr_joints.shape:
            max_delta = (np.abs(curr_joints - reset_joints)).max()
            steps = min(int(max_delta / 0.01), 100)

            for jnt in np.linspace(curr_joints, reset_joints, steps):
                c_a = np.zeros(14)
                c_a[:8] = jnt
                env.step(c_a)
                # env.step(jnt) # make xarm reset to reset_joints 
                time.sleep(0.001)

    elif args.agent == "dummy" or args.agent == "none":
        agent_cfg = {
            "_target_": "real_env.agents.agent.DummyAgent",
            "num_dofs": robot_client.num_dofs(),
        }
    elif args.agent == "policy":

        if cfg.get('vqvae', None) is not None:
            from il_policy.model.vqvae.vqvae_utils import load_vqvae
            vqvae = load_vqvae('bc_data/vq_model.pth', device='cuda:0')
            policy = hydra.utils.instantiate(cfg.policy, vqvae=vqvae)
        else:
            policy = hydra.utils.instantiate(cfg.policy)


        dataset = hydra.utils.instantiate(cfg.task.dataset)
        normalizer = dataset.get_normalizer()
        policy.set_normalizer(normalizer)


        from hydra.core.hydra_config import HydraConfig
        hydra_cfg = HydraConfig.get()
        run_dir = hydra_cfg.runtime.output_dir
        print(run_dir)
        pth_path = os.path.join(run_dir, 'policy_model.pth')
        policy.load_state_dict(torch.load(pth_path))
        policy = policy.cuda()
        policy.eval()
        # print(policy.normalizer['point_cloud'].params_dict['input_stats']['max'])

        action_dim = cfg.shape_meta.action.shape[0]

        agent_cfg = {
            "_target_": "real_env.agents.policy_agent_res.PolicyAgent",
            # "_target_": "real_env.agents.policy_agent_res_rtc.PolicyAgent",
            "policy": policy,
            'extrinsic': np.load(os.path.join(os.getcwd(), 'bc_data/extrinsic.npy')), 
            'To': cfg.n_obs_steps,
            'Ta': cfg.n_action_steps,
            'horizon': cfg.policy.horizon,
            'action_dim': action_dim,
        }
    else:
        raise ValueError("Invalid agent name")

    # env: xarm , agent: gello
    agent = instantiate_from_dict(agent_cfg)

    if args.agent == "gello":
        # going to start position
        print("Going to start position")
        start_pos = agent.act(env.get_obs())
        print('gello start pos: ', start_pos)
        # time.sleep(10)
        obs = env.get_obs()
        joints = obs["joint_positions"]
        print('xarm joint pos: ', joints)

        abs_deltas = np.abs(start_pos - joints)
        id_max_joint_delta = np.argmax(abs_deltas)

        max_joint_delta = 0.8
        if abs_deltas[id_max_joint_delta] > max_joint_delta:
            id_mask = abs_deltas > max_joint_delta
            print()
            ids = np.arange(len(id_mask))[id_mask]
            for i, delta, joint, current_j in zip(
                ids,
                abs_deltas[id_mask],
                start_pos[id_mask],
                joints[id_mask],
            ):
                print(
                    f"joint[{i}]: \t delta: {delta:4.3f} , leader: \t{joint:4.3f} , follower: \t{current_j:4.3f}"
                )
            return

        # print(f"Start pos: {len(start_pos)}", f"Joints: {len(joints)}")
        assert len(start_pos) == len(
            joints
        ), f"agent output dim = {len(start_pos)}, but env dim = {len(joints)}"

        max_delta = 0.05
        for _ in range(25):
            obs = env.get_obs()
            command_joints = agent.act(obs)

            c_a = np.zeros(14)
            current_joints = obs["joint_positions"]
            c_a[:8] = current_joints

            delta = command_joints - c_a
            max_joint_delta = np.abs(delta).max()
            if max_joint_delta > max_delta:
                delta = delta / max_joint_delta * max_delta
            
            env.step(c_a + delta)

            # c_action = np.zeros(14)
            # c_action[:8] = current_joints + delta
            # env.step(c_action)

        obs = env.get_obs()
        joints = obs["joint_positions"]
        c_a = np.zeros(14)
        c_a[:8] = joints
        action = agent.act(obs)
        if (action - c_a > 0.5).any():
            print("Action is too big")

            # print which joints are too big
            joint_index = np.where(action - c_a > 0.8)
            for j in joint_index:
                print(
                    f"Joint [{j}], leader: {action[j]}, follower: {joints[j]}, diff: {action[j] - joints[j]}"
                )
            exit()

    from real_env.utils.control_utils import SaveInterface, run_control_loop, run_control_loop_add_signal

    save_interface = None
    if args.use_save_interface:
        save_interface = SaveInterface(
            data_dir=args.data_dir, agent_name=args.agent, expand_user=True
        )

    time.sleep(3.0)  # wait for a moment to let everything settle

    run_control_loop_add_signal(env, agent, save_interface, use_colors=True)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).resolve().parent.parent.joinpath('il_policy', 'config')),
)
def hydra_main(cfg: DictConfig) -> None:
    # args = tyro.cli(Args)
    args = Args
    main(args, cfg)

if __name__ == "__main__":
    hydra_main()
