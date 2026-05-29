import time
from xarm.wrapper import XArmAPI

# 你的机械臂 IP
ROBOT_IP = "192.168.1.245"

def rescue_gripper():
    arm = XArmAPI(ROBOT_IP)
    
    # 1. 基础准备
    arm.motion_enable(True)
    arm.clean_error()
    arm.clean_warn()
    arm.set_mode(0)
    arm.set_state(0)
    time.sleep(1)

    print(">>> [Step 1] 尝试用 115200 连接夹爪...")
    # 先把控制器的波特率设为 115200，看看能不能连上夹爪
    arm.set_tgpio_modbus_baudrate(115200)
    time.sleep(1)
    
    # 尝试读取一下夹爪状态，看它是否响应
    code, _ = arm.get_gripper_err_code()
    
    if code == 0:
        print(">>> 成功！在 115200 波特率下找到了夹爪！")
        print(">>> [Step 2] 正在将夹爪波特率修改为 2,000,000 (2M)...")
        
        # 【关键操作】通过 Modbus 指令修改夹爪内部寄存器
        # xArm 夹爪修改波特率通常依赖 set_tgpio_modbus_baudrate 后跟一次 enable
        # 但为了保险，我们先在当前波特率下 disable 它，再切波特率
        arm.set_gripper_enable(False)
        
        # 这一步最关键：告诉控制器“以后我们要用 2M”
        # 当我们切换控制器的波特率时，xArm 的内部机制通常会尝试同步夹爪
        ret = arm.set_tgpio_modbus_baudrate(2000000)
        print(f">>> 控制器已切换至 2M，结果: {ret}")
        time.sleep(1)
        
        # 再次 Enable，如果夹爪同步成功，这里应该能通过
        print(">>> [Step 3] 正在验证 2M 通讯...")
        ret = arm.set_gripper_enable(True)
        time.sleep(1)
        
        if ret == 0:
            print("\n============ 修复成功 ============")
            print("夹爪已成功改回 2M 波特率。")
            print("现在你可以断电，把力传感器装回去，然后两个一起用了。")
            print("==================================")
        else:
            print(">>> 警告：切换后连接失败。可能夹爪没跟过来。")
            
    else:
        print(f">>> 在 115200 下没找到夹爪 (Code {code})。")
        print(">>> 尝试直接测试 2,000,000 (可能它本来就是好的？)...")
        
        arm.set_tgpio_modbus_baudrate(2000000)
        time.sleep(1)
        code, _ = arm.get_gripper_err_code()
        
        if code == 0:
            print("\n>>> 虚惊一场！夹爪本来就是在 2M 模式下的。")
            print("如果之前报错，可能是物理接触不良或力传感器冲突。")
        else:
            print("\n>>> 严重错误：115200 和 2M 都找不到夹爪。")
            print("可能情况：")
            print("1. 你之前改的波特率不是 115200（比如是 9600？）")
            print("2. 夹爪没有通电（检查接线）。")

    arm.disconnect()

if __name__ == "__main__":
    rescue_gripper()