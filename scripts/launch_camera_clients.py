from dataclasses import dataclass
from typing import Tuple

import numpy as np
import tyro
import time

from real_env.zmq_core.camera_node import ZMQClientCamera
import open3d as o3d
import fpsample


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


@dataclass
class Args:
    ports: Tuple[int, ...] = (5000, )
    hostname: str = "127.0.0.1"
    highres: bool = False
    # hostname: str = "128.32.175.167"


def main(args):
    cameras = []
    import cv2

    from real_env.constants import points_num
    downsample_num = points_num * 1

    images_display_names = []
    vis_list = []  
    pcd_list = []  

    for port in args.ports:
        cameras.append(ZMQClientCamera(port=port, host=args.hostname))
        images_display_names.append(f"image_{port}")
        cv2.namedWindow(images_display_names[-1], cv2.WINDOW_NORMAL)

        

    flag = True
    while True:
        for i, (display_name, camera) in enumerate(zip(images_display_names, cameras)):
            if args.highres:
                image = camera.read()
                cv2.imshow(display_name, image[:, :, ::-1])
                cv2.waitKey(1)
            else:
                t1 = time.time()
                image, depth, intrinsic, depth_scale, pc_frame = camera.read()
                t2 = time.time()
                print(f"Camera port {args.ports[i]} read time: {t2 - t1:.4f} s")
                stacked_depth = np.dstack([depth, depth, depth]).astype(np.uint8)
                image_depth = cv2.hconcat([image[:, :, ::-1], stacked_depth])
                cv2.imshow(display_name, image_depth)
                cv2.waitKey(1)

                
                # pc_frame = depth2point(depth[..., 0]*depth_scale, image, intrinsic)
                # # pc_frame = downsample_with_fps(pc_frame, num_points=downsample_num)
                # pc_frame = downsample_with_fps(pc_frame, num_points=4096)
                # print(f"point cloud shape: {pc_frame.shape}, time: {time.time() - t1:.4f}s, dtype: {pc_frame.dtype}")

                if flag:
                    vis = o3d.visualization.Visualizer()
                    vis.create_window(
                        window_name=f'port {port}', width=800, height=600
                    )
                    pcd = o3d.geometry.PointCloud()
                    first_pc = pc_frame
                    xyz = first_pc[:, :3] * 1.
                    colors = first_pc[:, 3:] * 1.
                    pcd.points = o3d.utility.Vector3dVector(xyz)
                    pcd.colors = o3d.utility.Vector3dVector(colors)
                    vis.add_geometry(pcd)

                    vis_list.append(vis)
                    pcd_list.append(pcd)
                    flag = False
                else:
                    xyz = pc_frame[:, :3] * 1.
                    colors = pc_frame[:, 3:] * 1.
                    pcd_list[i].points = o3d.utility.Vector3dVector(xyz)
                    pcd_list[i].colors = o3d.utility.Vector3dVector(colors)
                    vis_list[i].update_geometry(pcd_list[i])
                    vis_list[i].poll_events()
                    vis_list[i].update_renderer()

                    # save the point cloud as ply file
                    # o3d.io.write_point_cloud(f'bc_data/images/pcd.pcd', pcd_list[i])

            


if __name__ == "__main__":
    main(tyro.cli(Args))
