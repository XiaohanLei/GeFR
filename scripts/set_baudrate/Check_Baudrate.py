import time
from xarm.wrapper import XArmAPI

ROBOT_IP = '192.168.1.245'

def probe_gripper_baud(arm, baudrate):
    print(f"\n🔍 正在侦测波特率: {baudrate} ...")
    
    # 1. 强制设置主机波特率
    arm.clean_error()
    arm.set_tgpio_modbus_baudrate(baudrate)
    time.sleep(1) # 等待生效
    
    # 2. 发送原始 Modbus 指令 (读取 Gripper 状态/版本)
    # ID=8, Func=03, Addr=0x0801(配置位) 或 0x0200(状态位), Len=1
    # 这是一个最简单的读指令
    raw_cmd = [0x08, 0x03, 0x02, 0x00, 0x00, 0x01]
    
    # 使用底层透传，不经过控制器的高级逻辑
    code, data = arm.getset_tgpio_modbus_data(raw_cmd)
    
    if code == 0 and len(data) > 0:
        print(f"✅ 捕获到回应！")
        print(f"   -> 数据: {[hex(x) for x in data]}")
        return True
    else:
        print(f"❌ 无回应 (Code {code})")
        return False

if __name__ == "__main__":
    print("--- 启动 Gripper 波特率测谎仪 ---")
    arm = XArmAPI(ROBOT_IP)
    time.sleep(0.5)
    
    # 为了防止干扰，先关闭内置驱动
    arm.set_gripper_enable(0)
    arm.set_ft_sensor_enable(0)
    time.sleep(1)

    print("开始测试...")
    
    # 诊断 1: 测试 2,000,000
    res_2m = probe_gripper_baud(arm, 2000000)
    
    # 诊断 2: 测试 115,200
    res_115k = probe_gripper_baud(arm, 115200)
    
    print("\n================ 最终结论 ================")
    if res_2m and not res_115k:
        print("👉 真相：Gripper 是 2,000,000 (标准高速)")
    elif not res_2m and res_115k:
        print("👉 真相：Gripper 是 115,200 (低速模式)")
    elif res_2m and res_115k:
        print("👉 见鬼了：两个都通？可能Gripper支持自动适应？(极少见)")
    else:
        print("👉 没救了：两个都不通。可能ID不是8，或者坏了。")