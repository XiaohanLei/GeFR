from dataclasses import dataclass
from pathlib import Path

import tyro

from real_env.robots.robot import BimanualRobot, PrintRobot
from real_env.zmq_core.robot_node import ZMQServerRobot


@dataclass
class Args:
    right: bool = True
    robot: str = "xhand" # xhand | xarm
    robot_port: int = 6001
    hostname: str = "127.0.0.1"
    robot_ip: str = "192.168.1.197" # right
    robot_ip_left: str = "192.168.1.245" # left
    # 0 left 1 right
    serial_port: str = "/dev/ttyUSB2"
    serial_port_left: str = "/dev/ttyUSB1"




def launch_robot_server(args: Args):
    print(args.right)
    port = args.robot_port

    if args.robot == "xarm":
        from real_env.robots.xarm_robot import XArmRobot
        ip = args.robot_ip if args.right else args.robot_ip_left
        robot = XArmRobot(ip=ip)
    elif args.robot == "xhand":
        from real_env.robots.xhand_robot import XHandRobot
        se_p = args.serial_port if args.right else args.serial_port_left
        print("Using serial port:", se_p)
        if args.right:
            # robot = XHandRobot(protocol="EtherCAT", real=True, control_frequency=30.0)
            robot = XHandRobot(protocol="RS485", serial_port=se_p, real=True, control_frequency=30.0, right=True)
        else:
            robot = XHandRobot(protocol="RS485", serial_port=se_p, real=True, control_frequency=30.0, right=False)
    elif args.robot == 'xarmwog':
        from real_env.robots.xarm_robot_wo_gripper import XArmRobotwoGripper
        ip = args.robot_ip if args.right else args.robot_ip_left
        robot = XArmRobotwoGripper(ip=ip)
    elif args.robot == 'xarm_adm':
        from real_env.robots.xarm_admittacev3 import XArmRobot
        ip = args.robot_ip_left
        robot = XArmRobot(ip=ip, control_frequency=200.0)

    else:
        raise NotImplementedError(
            f"Robot {args.robot} not implemented, choose one of: sim_ur, xarm, ur, bimanual_ur, none"
        )
    server = ZMQServerRobot(robot, port=port, host=args.hostname)
    print(f"Starting robot server on port {port}")
    server.serve()


def main(args):
    launch_robot_server(args)


if __name__ == "__main__":
    main(tyro.cli(Args))
