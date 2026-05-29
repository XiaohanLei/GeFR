import os
import time
import threading
import copy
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

        # --- Threading & Buffer Setup ---
        self._lock = threading.Lock()
        self._running = True
        
        # This will hold the requested image size from the main thread
        self._req_img_size: Optional[Tuple[int, int]] = None
        
        # This holds the fully processed result tuple: (image, depth, intrinsic, scale, pointcloud)
        self._latest_result: Optional[Tuple] = None

        # Start the background processing loop
        self._thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._thread.start()

        # Block main thread briefly until first frame is ready to avoid None return on immediate read
        print("Waiting for camera warmup...")
        while self._latest_result is None:
            time.sleep(0.01)
        print("Camera ready.")

    def stop(self):
        """Stop the background thread and pipeline."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join()
        self._pipeline.stop()

    def _processing_loop(self):
        """
        Background loop that fetches frames AND performs the heavy lifting:
        resizing, rotation, and point cloud generation.
        """
        import cv2
        import numpy as np
        
        while self._running:
            try:
                # 1. Fetch from hardware (Blocking call, but inside thread)
                frames = self._pipeline.wait_for_frames()
                aligned_frames = self._align.process(frames)

                color_frame = aligned_frames.get_color_frame()
                depth_frame = aligned_frames.get_depth_frame()

                if not color_frame or not depth_frame:
                    continue

                # 2. Extract raw data
                color_image = np.asanyarray(color_frame.get_data())
                depth_image = np.asanyarray(depth_frame.get_data())
                
                intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
                intrinsic_np = np.array([[intrinsics.fx, 0, intrinsics.ppx],
                                         [0, intrinsics.fy, intrinsics.ppy],
                                         [0, 0, 1]])
                depth_scale = depth_frame.get_units()

                # 3. Process data (CPU intensive)
                # Check what size the main thread wants
                current_req_size = self._req_img_size

                if current_req_size is None:
                    image = color_image[:, :, ::-1]
                    depth = depth_image
                else:
                    image = cv2.resize(color_image, current_req_size)[:, :, ::-1]
                    depth = cv2.resize(depth_image, current_req_size)

                # rotate 180 degree's because everything is upside down in order to center the camera
                if self._flip:
                    image = cv2.rotate(image, cv2.ROTATE_180)
                    depth = cv2.rotate(depth, cv2.ROTATE_180)[:, :, None]
                else:
                    depth = depth[:, :, None]

                # Point cloud generation is the heaviest part
                pc_frame = depth2point(depth[..., 0]*depth_scale, image, intrinsic_np)
                pc_frame = downsample_with_fps(pc_frame, num_points=points_num)

                # 4. Store the final result safely
                result_tuple = (image, depth, intrinsic_np, depth_scale, pc_frame)
                
                with self._lock:
                    self._latest_result = result_tuple

            except Exception as e:
                print(f"[Camera Thread Error]: {e}")
                time.sleep(0.1)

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
        # Update the requested size for the background thread to pick up in next loop
        self._req_img_size = img_size

        # Instantly retrieve the latest fully processed result
        with self._lock:
            if self._latest_result is None:
                return None, None, None, None, None
            # Return a copy or direct reference? 
            # Since numpy arrays are mutable, strictly speaking we should copy if the user modifies them.
            # But for performance in RL loops, returning the reference is usually fine if we don't write to it.
            # We copy the tuple unpacking to be safe.
            return copy.deepcopy(self._latest_result)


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
        # Note: read() is now non-blocking
        res = camera.read()
        if res[0] is None:
            continue
        image, depth, _, _, pc_frame = res # Unpack 5 elements
        
        depth_vis = np.concatenate([depth, depth, depth], axis=-1)
        # normalize depth for visualization
        depth_vis = (depth_vis / np.max(depth_vis) * 255).astype(np.uint8)

        key = cv2.waitKey(1)
        cv2.imshow("image", image[:, :, ::-1])
        cv2.imshow("depth", depth_vis)
        
        print(f"Frame {counter}: PC shape {pc_frame.shape}")

        if key == ord("s"):
            cv2.imwrite(f"images/image_{counter}.png", image[:, :, ::-1])
            cv2.imwrite(f"images/depth_{counter}.png", depth_vis)
        if save_datastream:
            cv2.imwrite(f"stream/image_{counter}.png", image[:, :, ::-1])
            cv2.imwrite(f"stream/depth_{counter}.png", depth_vis)
        counter += 1
        if key == 27:
            break


if __name__ == "__main__":
    device_ids = get_device_ids()
    print(f"Found {len(device_ids)} devices")
    print(device_ids)
    rs = RealSenseCamera(flip=False, device_id=device_ids[0])
    im, depth, intr, scale, pc = rs.read()
    _debug_read(rs, save_datastream=True)
    rs.stop()