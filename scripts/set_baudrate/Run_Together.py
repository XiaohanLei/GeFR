import sys
import time
import struct
from xarm.wrapper import XArmAPI

ROBOT_IP = '192.168.1.245'

# ==========================================
# 辅助函数：将Modbus原始字节转换为力数据
# ==========================================
def parse_ft_data(response_bytes):
    """
    解析力传感器返回的 Hex 数据。
    假设返回格式为: [ID, Func, Bytes, D1_H, D1_L, ... , CRC_L, CRC_H]
    xArm 力传感器通常返回 6个通道的力/力矩数据 (Fx, Fy, Fz, Tx, Ty, Tz)
    """
    # 简单的完整性检查
    if len(response_bytes) < 3 + 12: # 至少 ID+Func+Len + 6*2字节数据
        return None
    
    # 提取数据段 (去掉前3个字节头: ID, Func, Len)
    raw_data = response_bytes[3:-2] # 去掉头和最后的CRC
    
    # 转换为有符号整数 (Big-endian short)
    count = len(raw_data) // 2
    values = []
    for i in range(count):
        val = (raw_data[i*2] << 8) | raw_data[i*2+1]
        # 处理符号位 (16位有符号整数)
        if val > 32767:
            val -= 65536
        
        # 除以比例因子 (通常 xArm 传感器的比例因子是 100 或 1000，具体取决于型号)
        # 这里假设是 100，如果读数偏大/偏小，请调整这个 divisor
        divisor = 100.0 
        values.append(val / divisor)
        
    return values

def run_pure_modbus_mode():
    print("--- 启动全手动 Modbus 模式 (Pure Driver) ---")
    print("⚠️  本模式不使用控制器内置驱动，完全绕过资源锁。")
    
    arm = XArmAPI(ROBOT_IP)
    time.sleep(0.5)

    # 1. 彻底关闭所有内置驱动 (核心步骤)
    print("1. 正在关闭所有内置末端驱动...")
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)
    
    # 必须显式关闭，释放 RS485 总线控制权
    arm.set_ft_sensor_enable(0) 
    arm.set_gripper_enable(0)
    time.sleep(1)

    # 2. 设置波特率
    print("2. 确保总线波特率为 115200...")
    arm.set_tgpio_modbus_baudrate(115200)
    time.sleep(1)

    # 3. 初始化 Gripper (手动)
    # 开启 Gripper 使能 (ID=8, Addr=0x0800, Val=1)
    print("3. 初始化 Gripper (ID: 8)...")
    modbus_enable_gripper = [0x08, 0x06, 0x08, 0x00, 0x00, 0x01]
    code, _ = arm.getset_tgpio_modbus_data(modbus_enable_gripper)
    if code != 0:
        print(f"❌ Gripper 初始化失败，Code: {code} (请检查接线或波特率)")
        return
    else:
        print("✅ Gripper 已使能")
    time.sleep(1)

    # 4. 初始化力传感器 (手动)
    # 部分传感器上电即工作，不需要初始化。
    # 这里我们尝试读取一次 ID 9，确认它在线
    print("4. 测试力传感器通信 (ID: 9)...")
    
    # 构建读取指令: ID=9, Func=03, Start=0x0000, Len=6 (读6个寄存器)
    # 注意：如果不通，可能是起始地址不同，常见有 0x0000, 0x0032, 0x0001
    ft_read_cmd = [0x09, 0x03, 0x00, 0x00, 0x00, 0x06]
    
    code, response = arm.getset_tgpio_modbus_data(ft_read_cmd)
    if code == 0 and len(response) > 5:
        print(f"✅ 力传感器连接成功! 原始回包: {[hex(x) for x in response]}")
    else:
        print(f"❌ 力传感器读取失败! Code: {code}, Resp: {response}")
        print("   -> 可能原因：ID不是9，或者起始地址不是0x0000。")
        print("   -> 如果你使用的是坤维(KunWei)传感器，尝试更改波特率或ID。")
        # 即使失败也继续，方便调试 Gripper
        
    print("--- 进入主循环 (Ctrl+C 退出) ---")
    
    try:
        loop_count = 0
        while True:
            # --- A. 手动读取力数据 ---
            # 这一步会有一点网络延迟，频率大概能做到 50-100Hz
            code, ft_raw = arm.getset_tgpio_modbus_data(ft_read_cmd)
            
            ft_values = [0]*6
            if code == 0:
                parsed = parse_ft_data(ft_raw)
                if parsed and len(parsed) >= 6:
                    ft_values = parsed
                    # 打印 Z 轴力 (通常是第3个数据)
                    if loop_count % 20 == 0:
                        print(f"[{loop_count}] Force Z: {ft_values[2]:.2f} (Raw: {ft_raw[7:9]})")
            else:
                if loop_count % 50 == 0:
                    print(f"⚠️ 力传感器读取超时/错误 (Code {code})")

            # --- B. 控制 Gripper ---
            target_pos = -1
            if loop_count % 200 == 0:
                target_pos = 0     # Close
            elif loop_count % 200 == 100:
                target_pos = 850   # Open

            if target_pos != -1:
                # 构造位置写入指令: ID=8, Func=06 (写单个), Addr=0x0900
                val_h = (target_pos >> 8) & 0xFF
                val_l = target_pos & 0xFF
                gripper_cmd = [0x08, 0x06, 0x09, 0x00, val_h, val_l]
                
                # 发送指令，不等待回包太久，因为我们要保证循环速度
                arm.getset_tgpio_modbus_data(gripper_cmd)
                print(f"   -> Gripper 动作: {target_pos}")

            loop_count += 1
            # 这里的延时取决于网络环境，太快会导致 RS485 拥堵
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n停止运行...")
        arm.disconnect()

if __name__ == "__main__":
    run_pure_modbus_mode()