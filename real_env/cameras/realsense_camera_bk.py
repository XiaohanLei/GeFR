import os
import time
from typing import List, Optional, Tuple

import numpy as np

from real_env.cameras.camera import CameraDriver

import fpsample
from real_env.constants import points_num


def depth2point(depth: np.ndarray, rgb: np.ndarray, intrinsic: np.ndarray, max_distance: float = 3.0) -> np.ndarray:
    """
    Convert depth to point cloud.
    Args:
        depth: depth image
        intrinsic: intrinsic matrix 
    """

    from real_env.constants import table_top_box, depth_rescale

    depth = depth[::depth_rescale, ::depth_rescale]
    rgb = rgb[::depth_rescale, ::depth_rescale, :]
    intrinsic = intrinsic / depth_rescale
    intrinsic[2, 2] = 1.0

    h, w = depth.shape
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    u = u.flatten()
    v = v.flatten()
    z = depth.flatten()
    

    mask = (z <= max_distance) & (z > 0.25)  
    u = u[mask]
    v = v[mask]
    z = z[mask]
    
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    
    rgb = rgb.reshape(-1, 3)[mask] / 255.0  
    xyz = np.column_stack([x, y, z])  # (N, 3)

    extrinsic = np.load('bc_data/extrinsic.npy')

    # apply extrinsic transformation
    xyz_homogeneous = np.hstack([xyz, np.ones((xyz.shape[0], 1))]) 
    xyz_transformed = (extrinsic @ xyz_homogeneous.T).T[:, :3]

    # get box mask
    box_mask = (
        (xyz_transformed[:, 0] >= table_top_box[0][0]) & (xyz_transformed[:, 0] <= table_top_box[0][1]) &
        (xyz_transformed[:, 1] >= table_top_box[1][0]) & (xyz_transformed[:, 1] <= table_top_box[1][1]) &
        (xyz_transformed[:, 2] >= table_top_box[2][0]) & (xyz_transformed[:, 2] <= table_top_box[2][1])
    )   
    xyz_filtered = xyz_transformed[box_mask]
    rgb_filtered = rgb[box_mask]    
    pointcloud = np.hstack([xyz_filtered, rgb_filtered])
    return pointcloud  # return only xyz coordinates


def downsample_with_fps(points: np.ndarray, num_points: int = 512) -> np.ndarray:
    if len(points) <= num_points:
        print(f"point num {len(points)} less than target num {num_points}, no downsampling.")
        return points
    # sampled_indices = fpsample.fps_sampling(points, num_points)
    new_points = points * 1.
    sampled_indices = fpsample.bucket_fps_kdline_sampling(points[..., :3], num_points, h=9)
    return new_points[sampled_indices]



def get_device_ids() -> List[str]:
    import pyrealsense2 as rs

    ctx = rs.context()
    devices = ctx.query_devices()
    device_ids = []
    for dev in devices:
        dev.hardware_reset()
        device_ids.append(dev.get_info(rs.camera_info.serial_number))
    time.sleep(2)
    return device_ids


class RealSenseCamera(CameraDriver):
    def __repr__(self) -> str:
        return f"RealSenseCamera(device_id={self._device_id})"

    def __init__(self, device_id: Optional[str] = None, flip: bool = False):
        import pyrealsense2 as rs

        self._device_id = device_id

        if device_id is None:
            ctx = rs.context()
            devices = ctx.query_devices()
            for dev in devices:
                dev.hardware_reset()
            time.sleep(2)
            self._pipeline = rs.pipeline()
            config = rs.config()
        else:
            self._pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(device_id)

        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        # config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.color, 960, 540, rs.format.bgr8, 30)
        profile = self._pipeline.start(config)
        self._align = rs.align(rs.stream.color)
        self._flip = flip


        self._exposure = 500
        color_sensor = profile.get_device().first_color_sensor()
        if color_sensor.supports(rs.option.enable_auto_exposure):
            color_sensor.set_option(rs.option.enable_auto_exposure, 0)
        
        if color_sensor.supports(rs.option.exposure):
            exp_range = color_sensor.get_option_range(rs.option.exposure)
            clamped_exposure = max(exp_range.min, min(self._exposure, exp_range.max))
            color_sensor.set_option(rs.option.exposure, clamped_exposure)
            print(f"set exposure time: {clamped_exposure} us")

    def read(
        self,
        img_size: Optional[Tuple[int, int]] = None,  # farthest: float = 0.12
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Read a frame from the camera.

        Args:
            img_size: The size of the image to return. If None, the original size is returned.
            farthest: The farthest distance to map to 255.

        Returns:
            np.ndarray: The color image, shape=(H, W, 3)
            np.ndarray: The depth image, shape=(H, W, 1)
            intrinsic
            scale
        """
        import cv2

        frames = self._pipeline.wait_for_frames()
        aligned_frames = self._align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        color_image = np.asanyarray(color_frame.get_data())

        depth_frame = aligned_frames.get_depth_frame()
        intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        intrinsic_np = np.array([[intrinsics.fx, 0, intrinsics.ppx],
                                            [0, intrinsics.fy, intrinsics.ppy],
                                            [0, 0, 1]])
        depth_scale = depth_frame.get_units()
        depth_image = np.asanyarray(depth_frame.get_data())
        # depth_image = cv2.convertScaleAbs(depth_image, alpha=0.03)
        if img_size is None:
            image = color_image[:, :, ::-1]
            depth = depth_image
        else:
            image = cv2.resize(color_image, img_size)[:, :, ::-1]
            depth = cv2.resize(depth_image, img_size)

        # rotate 180 degree's because everything is upside down in order to center the camera
        if self._flip:
            image = cv2.rotate(image, cv2.ROTATE_180)
            depth = cv2.rotate(depth, cv2.ROTATE_180)[:, :, None]
        else:
            depth = depth[:, :, None]


        pc_frame = depth2point(depth[..., 0]*depth_scale, image, intrinsic_np)
        pc_frame = downsample_with_fps(pc_frame, num_points=points_num)

        return image, depth, intrinsic_np, depth_scale, pc_frame


def _debug_read(camera, save_datastream=False):
    import cv2

    cv2.namedWindow("image")
    cv2.namedWindow("depth")
    counter = 0
    if not os.path.exists("images"):
        os.makedirs("images")
    if save_datastream and not os.path.exists("stream"):
        os.makedirs("stream")
    while True:
        time.sleep(0.1)
        image, depth = camera.read()
        depth = np.concatenate([depth, depth, depth], axis=-1)
        key = cv2.waitKey(1)
        cv2.imshow("image", image[:, :, ::-1])
        cv2.imshow("depth", depth)
        if key == ord("s"):
            cv2.imwrite(f"images/image_{counter}.png", image[:, :, ::-1])
            cv2.imwrite(f"images/depth_{counter}.png", depth)
        if save_datastream:
            cv2.imwrite(f"stream/image_{counter}.png", image[:, :, ::-1])
            cv2.imwrite(f"stream/depth_{counter}.png", depth)
        counter += 1
        if key == 27:
            break


if __name__ == "__main__":
    device_ids = get_device_ids()
    print(f"Found {len(device_ids)} devices")
    print(device_ids)
    rs = RealSenseCamera(flip=False, device_id=device_ids[0])
    im, depth = rs.read()
    _debug_read(rs, save_datastream=True)
