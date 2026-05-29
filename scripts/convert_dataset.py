import os
import sys
import argparse
import zarr
import numpy as np
import pickle
from tqdm import tqdm
from termcolor import cprint
from typing import Dict, Any, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import shutil
from real_env.constants import points_num, table_top_box, depth_rescale


# -------------------------- 1. 修复：按Chunk批量处理帧（支持多进程安全写入） --------------------------
def process_frame_batch(
    batch_idx: int,
    batch_frames: List[Tuple[int, str]],  # (global_frame_idx, frame_path)
    args: argparse.Namespace,
    sample_frame: Dict[str, Any],  # 用于获取图像尺寸，避免每个进程重复加载
    state_dim: int,
    force_dim: int, 
    action_dim: int
) -> Dict[str, Any]:
    """
    批量处理1个Chunk的帧，返回完整的Chunk数据（确保多进程写入不冲突）
    返回格式：{batch_idx, valid, chunk_data, error}
    """
    try:
        cam_name = 'base'
        chunk_size = args.chunk_size
        num_points = sample_frame[f'{cam_name}_pc'].shape[0]  
        
        chunk_point_cloud = np.zeros((chunk_size, num_points, 6), dtype=np.float32)
        chunk_state = np.zeros((chunk_size, state_dim), dtype=np.float32) 
        chunk_force = np.zeros((chunk_size, force_dim), dtype=np.float32) 
        chunk_action = np.zeros((chunk_size, action_dim), dtype=np.float32) 
        batch_valid_count = 0  # 记录当前batch的有效帧数量
        
        # 2. 处理当前batch的每帧
        for local_idx, (global_frame_idx, frame_path) in enumerate(batch_frames):
            frame_basename = os.path.basename(frame_path)
            # print(frame_path)
            with open(frame_path, 'rb') as f:
                frame_data = pickle.load(f)
            
            pointcloud = frame_data.get(f'{cam_name}_pc').astype(np.float32)
            joint_pos = frame_data.get('joint_positions')
            gripper_pos = frame_data.get('gripper_position')
            ee_pos_quat = frame_data.get('ee_pos_quat') 

            ft_sensor = frame_data.get('ft_sensor').astype(np.float32) 

            control = frame_data.get('control').astype(np.float32)
            
            # print('joint', joint_pos, 'gripper', gripper_pos, 'ee_pos', ee_pos_quat, 'ft', ft_sensor)
            state = np.concatenate([
                joint_pos,
                gripper_pos,
                ee_pos_quat,
                # ft_sensor
            ]).astype(np.float32) 

            chunk_point_cloud[local_idx] = pointcloud
            chunk_state[local_idx] = state
            chunk_force[local_idx] = ft_sensor
            chunk_action[local_idx] = control[:action_dim] ##############IMPORTANT

            
            batch_valid_count += 1
        
        # 3. 整理返回结果（包含完整Chunk数据）
        return {
            'batch_idx': batch_idx,
            'valid': True,
            'chunk_data': {
                'point_cloud': chunk_point_cloud,
                'state': chunk_state,
                'force': chunk_force,
                'action': chunk_action,
                'valid_count': batch_valid_count
            },
            'error': None
        }
    except Exception as e:
        err_msg = f"Batch{batch_idx}异常：{str(e)}"
        cprint(err_msg, 'red')
        return {'batch_idx': batch_idx, 'valid': False, 'error': err_msg}


def safe_delete_dir(dir_path: str):
    if os.path.exists(dir_path):
        try:
            shutil.rmtree(dir_path, ignore_errors=True)
            cprint(f"成功删除现有目录：{dir_path}", 'green')
        except Exception as e:
            cprint(f"删除目录{dir_path}失败：{str(e)}，请手动删除后重试", 'red')
            sys.exit(1)


def get_sorted_frames(episode_dir: str) -> List[str]:
    pkl_files = [f for f in os.listdir(episode_dir) if f.endswith('.pkl')]
    pkl_files.sort()
    return [os.path.join(episode_dir, f) for f in pkl_files]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='bc_data/backup_gello/wipe_v1', help='原始数据集根目录')
    parser.add_argument('--root_dir', type=str, default='bc_data/data', help='zarr保存根目录')
    parser.add_argument('--task_name', type=str, default='force_wipe_v1', help='任务名称')
    parser.add_argument('--num_episodes', type=int, default=None, help='处理的episode数量（None表示全部）')
    parser.add_argument('--max_workers', type=int, default=16, help='并行进程数（默认CPU核心数-1）')
    parser.add_argument('--chunk_size', type=int, default=32, help='Zarr数据集的Chunk大小（建议32/64/128，需是2的倍数）')
    parser.add_argument('--compression_level', type=int, default=1, help='Zarr压缩等级（1=最快，9=最小，建议1~3）')
    return parser.parse_args()


# -------------------------- 3. 主函数（核心：按Chunk分配任务+批量写入） --------------------------
def main():
    args = parse_args()
    raw_data_root = args.data_root
    save_dir = os.path.join(args.root_dir, f'{args.task_name}.zarr')

    
    args.num_points = points_num  # 
    
    safe_delete_dir(save_dir)
    os.makedirs(save_dir, exist_ok=True)


    episode_dirs = [
        d for d in os.listdir(raw_data_root)
        if os.path.isdir(os.path.join(raw_data_root, d)) # and d.startswith('0825_')
    ]
    episode_dirs.sort()
    if args.num_episodes:
        episode_dirs = episode_dirs[:args.num_episodes]
    total_episodes = len(episode_dirs)
    if total_episodes == 0:
        cprint('未发现任何episode目录', 'red')
        return
    cprint(f"发现 {total_episodes} 个episode目录", 'green')

    # 建立全局帧映射
    frames_info: List[Tuple[int, str]] = []  # (global_frame_idx, frame_path)
    episode_frame_ranges: Dict[int, Tuple[int, int]] = {}  # episode_idx -> (start_idx, end_idx)
    global_frame_idx = 0
    for episode_idx, episode_dir in enumerate(episode_dirs):
        episode_path = os.path.join(raw_data_root, episode_dir)
        frame_paths = get_sorted_frames(episode_path)
        if not frame_paths:
            cprint(f'Warning: {episode_dir} 无pkl文件，跳过', 'yellow')
            continue
        # 记录当前episode的帧范围（全局索引）
        start_idx = global_frame_idx
        end_idx = global_frame_idx + len(frame_paths) - 1
        episode_frame_ranges[episode_idx] = (start_idx, end_idx)
        # 添加帧信息
        for frame_path in frame_paths:
            frames_info.append((global_frame_idx, frame_path))
            global_frame_idx += 1
    total_frames = len(frames_info)
    if total_frames == 0:
        cprint('无有效帧数据', 'red')
        return
    cprint(f"共 {total_frames} 个帧待处理，Chunk大小：{args.chunk_size}）", 'green')

    # 3. 按Chunk分组帧（核心：每个组对应1个Zarr Chunk）
    chunk_size = args.chunk_size
    num_batches = (total_frames + chunk_size - 1) // chunk_size  # 向上取整
    batches: List[List[Tuple[int, str]]] = []  # 每个元素是1个Chunk的帧列表
    for i in range(num_batches):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, total_frames)
        batches.append(frames_info[start:end])
    cprint(f"按Chunk分组完成：共 {num_batches} 个Batch（每个Batch最多{chunk_size}帧）", 'green')

    # 4. 预创建Zarr数据集（Chunk大小设为args.chunk_size，与Batch一致）
    sample_frame_path = frames_info[0][1]
    with open(sample_frame_path, 'rb') as f:
        sample_frame = pickle.load(f)

    num_points = sample_frame['base_pc'].shape[0] 

    state_dim = 0
    state_dim += sample_frame['joint_positions'].shape[0] 
    state_dim += sample_frame['gripper_position'].shape[0] 
    state_dim += sample_frame['ee_pos_quat'].shape[0] 

    force_dim = sample_frame['ft_sensor'].shape[0] 

    action_dim = sample_frame['control'].shape[0] 
    cprint(f"action dim {action_dim}", 'red')
    action_dim = 8 # enforce, except force
    
    compressor = zarr.Blosc(cname='zstd', clevel=args.compression_level, shuffle=1)
    zarr_root = zarr.group(save_dir)
    zarr_data = zarr_root.create_group('data')



    zarr_point_cloud = zarr_data.create_dataset(
        'point_cloud',
        shape=(total_frames, num_points, 6),
        dtype=np.float32,
        chunks=(chunk_size, num_points, 6),
        overwrite=True,
        compressor=compressor
    )
    zarr_state = None
    if 'joint_positions' in sample_frame:
        zarr_state = zarr_data.create_dataset(
            'state',
            shape=(total_frames, state_dim),
            dtype=np.float32,
            chunks=(chunk_size, state_dim),
            overwrite=True,
            compressor=compressor
        )
    zarr_force = None
    zarr_force = zarr_data.create_dataset(
        'force',
        shape=(total_frames, force_dim),
        dtype=np.float32,
        chunks=(chunk_size, force_dim),
        overwrite=True,
        compressor=compressor
    )
    zarr_action = None
    if 'control' in sample_frame:
        zarr_action = zarr_data.create_dataset(
            'action',
            shape=(total_frames, action_dim),
            dtype=np.float32,
            chunks=(chunk_size, action_dim),
            overwrite=True,
            compressor=compressor
        )
    

    max_workers = args.max_workers or (multiprocessing.cpu_count() - 1)

    max_workers = min(max_workers, num_batches)
    cprint(f'使用 {max_workers} 个进程并行处理 {num_batches} 个Batch', 'yellow')
    failed_batches = []
    total_valid_count = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交Batch任务（每个任务处理1个Batch）
        tasks = {
            executor.submit(
                process_frame_batch,
                batch_idx,
                batch_frames,
                args,
                sample_frame,  # 传递样本帧，避免每个进程重复加载
                state_dim,
                force_dim,
                action_dim
            ): batch_idx
            for batch_idx, batch_frames in enumerate(batches)
        }

        # 处理任务结果（按Batch索引写入，确保顺序正确）
        with tqdm(total=num_batches, desc='处理Batch（批量写入Zarr）') as pbar:
            for future in as_completed(tasks):
                batch_idx = tasks[future]
                result = future.result()
                if result['valid']:
                    chunk_data = result['chunk_data']
                    # 计算当前Batch在Zarr中的起始位置
                    start = batch_idx * chunk_size
                    end = min(start + chunk_size, total_frames)
                    zarr_point_cloud[start:end] = chunk_data['point_cloud'][:end - start]
                    if zarr_state and chunk_data['state'] is not None:
                        zarr_state[start:end] = chunk_data['state'][:end - start]
                    if zarr_force and chunk_data['force'] is not None:
                        zarr_force[start:end] = chunk_data['force'][:end - start]
                    if zarr_action and chunk_data['action'] is not None:
                        zarr_action[start:end] = chunk_data['action'][:end - start]
                    # 统计有效帧
                    total_valid_count += chunk_data['valid_count']
                else:
                    failed_batches.append((batch_idx, result['error']))
                pbar.update(1)

    # 6. 生成episode_ends（基于全局帧索引范围）
    cprint(f"\n处理统计：总帧{total_frames}，有效帧{total_valid_count}，失败Batch{len(failed_batches)}", 'green')
    zarr_meta = zarr_root.create_group('meta')
    episode_ends = []
    cumulative_valid = 0
    for episode_idx in sorted(episode_frame_ranges.keys()):
        start_idx, end_idx = episode_frame_ranges[episode_idx]
        # 统计当前episode的有效帧（简化：假设帧连续，实际可根据失败帧调整，此处够用）
        episode_frame_count = end_idx - start_idx + 1
        # 更精确的统计：需遍历帧是否有效，此处简化为“总帧-失败帧”，若需精确可扩展
        episode_valid_count = episode_frame_count - sum(
            1 for (b_idx, _) in failed_batches 
            if start_idx <= b_idx * chunk_size <= end_idx
        )
        episode_dir_name = episode_dirs[episode_idx]
        cprint(f"Episode {episode_idx}({episode_dir_name})：总帧{episode_frame_count}，有效帧{episode_valid_count}", 'green')
        if episode_valid_count == 0:
            cprint(f"Episode {episode_idx}：无有效帧，跳过", 'yellow')
            continue
        cumulative_valid += episode_valid_count
        episode_ends.append(cumulative_valid)

    if not episode_ends:
        cprint('错误：无有效episode数据', 'red')
        cprint(f"Zarr目录保留在 {save_dir}，请根据日志排查问题", 'red')
        return

    # 保存元数据
    zarr_meta.create_dataset(
        'episode_ends', data=np.array(episode_ends, dtype=np.int64),
        dtype=np.int64, overwrite=True, compressor=compressor
    )

    # 输出最终信息
    cprint(f'\n处理完成：', 'green')
    cprint(f'有效episode数量：{len(episode_ends)}', 'green')
    cprint(f'Zarr Chunk配置：point_cloud={zarr_point_cloud.chunks}', 'green')
    cprint(f'数据保存至 {save_dir}', 'green')


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()