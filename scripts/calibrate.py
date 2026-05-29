## License: Apache 2.0. See LICENSE file in root directory.
## Copyright(c) 2015-2017 Intel Corporation. All Rights Reserved.

###############################################
##      Open CV and Numpy integration        ##
###############################################

import pyrealsense2 as rs
import numpy as np
import cv2
import time
from scipy.spatial.transform import Rotation as R
from xarm.wrapper import XArmAPI

# 机械臂IP地址
ip = "192.168.1.197"
# ARUCO字典选择
ARUCO_DICT = cv2.aruco.DICT_4X4_50
PARAMS = cv2.aruco.DetectorParameters()

# 摄像头正中间时的机械臂位置（参考位置）
MIDDLE_POSITION = [485.5, 332.6, 275, 180, 5, 54]  # [x, y, z, rx, ry, rz]

position_offsets = [
    [0, 0, 0, 0, 0, 0],            # 中间位置
    
    # 右方位置+不同旋转
    [40, 0, 0, 20, 0, 0],          # 右移+X轴旋转
    [40, 0, 0, 0, 20, 0],          # 右移+Y轴旋转
    [40, 0, 0, 0, 0, 20],          # 右移+Z轴旋转
    
    # 左方位置+不同旋转
    [-40, 0, 0, -20, 0, 0],        # 左移+X轴反向旋转
    [-40, 0, 0, 0, -20, 0],        # 左移+Y轴反向旋转
    [-40, 0, 0, 0, 0, -20],        # 左移+Z轴反向旋转
    
    # 前方位置+不同旋转
    [0, 40, 0, 20, 20, 0],         # 前移+X,Y轴旋转
    [0, 40, 0, 0, 20, 20],         # 前移+Y,Z轴旋转
    
    # 后方位置+不同旋转
    [0, -40, 0, -20, -20, 0],      # 后移+X,Y轴反向旋转
    [0, -40, 0, 0, -20, -20],      # 后移+Y,Z轴反向旋转
    
    # 上方位置+不同旋转
    [0, 0, 40, 20, 0, 20],         # 上移+X,Z轴旋转
    [0, 0, 40, 0, 20, -20],        # 上移+Y,Z轴旋转
    
    # 下方位置+不同旋转
    [0, 0, -30, -20, 0, -20],      # 下移+X,Z轴反向旋转
    [0, 0, -30, 0, -20, 20],       # 下移+Y,Z轴反向旋转
    
    # 对角线位置+复合旋转
    [30, 30, 20, 15, 15, 15],      # 右上前方+复合旋转
    [-30, -30, -20, -15, -15, -15] # 左下后方+复合反向旋转
]

def detect_pose_aruco(image, intrinsics, distortion, dist=0.05):
    """检测ARUCO标志物并计算其在相机坐标系中的位姿"""
    gray_frame = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    detector = cv2.aruco.ArucoDetector(dictionary, PARAMS)
    corners, ids, rejectedImgPoints = detector.detectMarkers(gray_frame)

    # 绘制检测到的标志物
    frame = cv2.aruco.drawDetectedMarkers(image=image, corners=corners, ids=ids, borderColor=(0, 255, 0))

    success = False
    if ids is not None:
        # 计算旋转和平移向量
        rvecs, tvecs, _ = my_estimatePoseSingleMarkers(corners, dist, intrinsics, distortion)

        for rvec, tvec in zip(rvecs, tvecs):
            cv2.drawFrameAxes(frame, intrinsics, distortion, rvec, tvec, dist)
            success = True
    if success:
        return frame, rvecs[0], tvecs[0]
    else:
        return None
    

def my_estimatePoseSingleMarkers(corners, marker_size, mtx, distortion):
    marker_points = np.array([[-marker_size / 2, marker_size / 2, 0],
                              [marker_size / 2, marker_size / 2, 0],
                              [marker_size / 2, -marker_size / 2, 0],
                              [-marker_size / 2, -marker_size / 2, 0]], dtype=np.float32)
    trash = []
    rvecs = []
    tvecs = []
    for c in corners:
        nada, R, t = cv2.solvePnP(marker_points, c, mtx, distortion, False, cv2.SOLVEPNP_IPPE_SQUARE)
        rvecs.append(R)
        tvecs.append(t)
        trash.append(nada)
    return rvecs, tvecs, trash

def move_arm(arm, target_pos, speed=50, wait=True):
    """移动机械臂到目标位置"""
    # 设置运动参数
    arm.set_position(*target_pos, wait=wait, is_radian=False)
    # 等待机械臂稳定
    time.sleep(1.0)
    return arm.get_position(is_radian=True)

def generate_calibration_positions(base_pos, offsets):
    """根据基础位置和偏移量生成所有标定位置"""
    positions = []
    for offset in offsets:
        pos = [base_pos[i] + offset[i] for i in range(6)]
        # 确保位置在安全范围内
        pos[2] = max(100, pos[2])  # 最小z值，防止碰撞
        positions.append(pos)
    return positions

def main():
    # 初始化机械臂
    arm = XArmAPI(ip)
    arm.motion_enable(enable=True)
    arm.set_mode(0)  # 位置模式
    arm.set_state(0)
    
    # 初始化相机
    pipeline = rs.pipeline()
    config = rs.config()

    # 获取设备信息并配置流
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    device_product_line = str(device.get_info(rs.camera_info.product_line))

    found_rgb = False
    for s in device.sensors:
        if s.get_info(rs.camera_info.name) == 'RGB Camera':
            found_rgb = True
            break
    if not found_rgb:
        print("需要带彩色传感器的深度相机")
        exit(0)

    # 配置彩色流
    config.enable_stream(rs.stream.color, 960, 540, rs.format.bgr8, 30)

    # 开始流传输
    profile = pipeline.start(config)

    # 获取相机内参
    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    INTRINSICS = np.array([[intrinsics.fx, 0, intrinsics.ppx],
                        [0, intrinsics.fy, intrinsics.ppy],
                        [0, 0, 1]])
    print('相机内参: ', INTRINSICS)

    DISTORTION = np.array(intrinsics.coeffs)

    # 标定模式设置
    eye_on_hand = False
    counter = 0
    rmat_marker2camera_list = []
    tvec_marker2camera_list = []
    rmat_ee2base_list = []
    tvec_ee2base_list = []
    if not eye_on_hand:
        trans_camera2marker_list = []
        trans_base2ee_list = []

    try:
        # 生成所有标定位置
        calibration_positions = generate_calibration_positions(MIDDLE_POSITION, position_offsets)
        print(f"将自动移动到 {len(calibration_positions)} 个位置进行标定")
        
        # 先移动到中间位置
        print("移动到初始中间位置...")
        current_pos = move_arm(arm, MIDDLE_POSITION)[1]
        time.sleep(2)
        
        # 遍历所有标定位置
        for idx, target_pos in enumerate(calibration_positions):
            print(f"\n正在处理位置 {idx+1}/{len(calibration_positions)}")
            
            # 移动到目标位置
            current_pos = move_arm(arm, target_pos)[1]
            print(f"当前位置: {current_pos}")
            
            # 等待相机稳定
            time.sleep(1)
            
            # 获取图像帧
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                print("无法获取图像帧，跳过此位置")
                continue

            # 转换为numpy数组
            color_image = np.asanyarray(color_frame.get_data())
            
            # 检测标志物
            if eye_on_hand:
                results = None  # 眼在手外模式不使用此方法
            else:
                results = detect_pose_aruco(color_image, INTRINSICS, DISTORTION)
            
            # 如果检测成功，保存数据
            if results is not None:
                vis_images, rvec_marker2camera, tvec_marker2camera = results
                print("成功检测到标志物，保存数据...")
                
                # 处理相机到标志物的变换
                rmat_marker2camera = cv2.Rodrigues(rvec_marker2camera)[0]
                if not eye_on_hand:
                    trans_marker2camera = np.concatenate((rmat_marker2camera, tvec_marker2camera), axis=1)
                    trans_marker2camera = np.concatenate((trans_marker2camera, np.array([[0, 0, 0, 1]])), axis=0)
                    trans_camera2marker = np.linalg.inv(trans_marker2camera)
                    trans_camera2marker_list.append(trans_camera2marker)

                rmat_marker2camera_list.append(rmat_marker2camera)
                tvec_marker2camera_list.append(tvec_marker2camera.reshape((3, 1)))

                # 处理机械臂末端到基座的变换
                r_scipy = R.from_euler('xyz', current_pos[-3:], degrees=False)
                rmat_ee2base = r_scipy.as_matrix()
                tvec_ee2base = np.array(current_pos[:3]) / 1000.  # 转换为米
                
                rmat_ee2base_list.append(rmat_ee2base)
                tvec_ee2base_list.append(tvec_ee2base.reshape((3, 1)))

                # 显示图像
                cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
                cv2.imshow('RealSense', vis_images)
                cv2.waitKey(500)  # 短暂显示
                
                counter += 1
                print(f"已收集 {counter} 组数据")
                
                # 每收集4组数据就进行一次标定计算
                if counter >= 4:
                    if eye_on_hand:
                        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                                rmat_ee2base_list,
                                tvec_ee2base_list,
                                rmat_marker2camera_list,
                                tvec_marker2camera_list,
                                method=0
                            )
                    else:
                        cal_rmat_base2ee_list = [elem[:3, :3].T for elem in rmat_ee2base_list]
                        cal_tvec_base2ee_list = [-rmat.T @ tvec for rmat, tvec in zip(rmat_ee2base_list, tvec_ee2base_list)]
                        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                                cal_rmat_base2ee_list,
                                cal_tvec_base2ee_list,
                                rmat_marker2camera_list,
                                tvec_marker2camera_list,
                                method=0
                            )
                    print(f"当前标定结果 (第{counter}组数据):")
                    print("旋转矩阵:\n", R_cam2gripper)
                    print("平移向量:\n", t_cam2gripper)
            else:
                print("未检测到标志物，跳过此位置")
                cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
                cv2.imshow('RealSense', color_image)
                cv2.waitKey(500)

        # 所有位置处理完毕，计算最终标定结果
        print("\n所有位置处理完毕，计算最终标定结果...")
        if len(rmat_ee2base_list) >= 4:
            if eye_on_hand:
                R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                        rmat_ee2base_list,
                        tvec_ee2base_list,
                        rmat_marker2camera_list,
                        tvec_marker2camera_list,
                        method=0
                    )
            else:
                cal_rmat_base2ee_list = [elem[:3, :3].T for elem in rmat_ee2base_list]
                cal_tvec_base2ee_list = [-rmat.T @ tvec for rmat, tvec in zip(rmat_ee2base_list, tvec_ee2base_list)]
                R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                        cal_rmat_base2ee_list,
                        cal_tvec_base2ee_list,
                        rmat_marker2camera_list,
                        tvec_marker2camera_list,
                        method=0
                    )
            
            # 保存最终结果
            trans_cam2gripper = np.concatenate([R_cam2gripper, t_cam2gripper], axis=1)
            trans_cam2gripper = np.concatenate([trans_cam2gripper, np.array([[0, 0, 0, 1]])], axis=0)
            np.save('bc_data/extrinsic.npy', trans_cam2gripper)
            
            print("最终标定结果:")
            print("旋转矩阵:\n", R_cam2gripper)
            print("平移向量:\n", t_cam2gripper)
            print("标定结果已保存到 extrinsic.npy")
        else:
            print("收集的数据不足，无法完成标定")
        
        # 移动回中间位置
        print("\n移动回中间位置...")
        move_arm(arm, MIDDLE_POSITION)

    except Exception as e:
        print(f"发生错误: {e}")
        # 出错时也尝试移回中间位置
        print("尝试移回中间位置...")
        move_arm(arm, MIDDLE_POSITION)
    finally:
        # 清理资源
        cv2.destroyAllWindows()
        pipeline.stop()
        arm.disconnect()

if __name__=="__main__":
    main()
