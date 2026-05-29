from dataclasses import dataclass
from typing import Tuple

import numpy as np
import tyro
import time

from real_env.zmq_core.robot_node import ZMQClientRobot
import open3d as o3d
import fpsample




@dataclass
class Args:
    port: int = 6001
    hostname: str = "127.0.0.1"
    # hostname: str = "128.32.175.167"


def main(args):
    robot_client = ZMQClientRobot(port=6001, host=args.hostname)


    while True:
        
        obs = robot_client.get_observations()
        for key, value in obs.items():
            print(f"{key}: {value}")
        time.sleep(1.0)

            


if __name__ == "__main__":
    main(tyro.cli(Args))
