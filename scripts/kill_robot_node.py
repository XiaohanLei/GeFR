import psutil
import time

def kill_processes_by_name(name):
    for _ in range(3): 
        killed = False
        for process in psutil.process_iter(['pid', 'cmdline', 'name', 'username']):
            try:
                cmdline = process.info['cmdline']
                if not cmdline:
                    continue
                if (name in ' '.join(cmdline) and 
                    'python' in process.info['name'].lower()):
                    
                    print(f"FIND PROCESS {process.info['pid']} (USER: {process.info['username']})")

                    for child in process.children(recursive=True):
                        print(f"  KILL SUBPROCESS {child.pid}")
                        child.kill()

                    print(f"  杀死主进程 {process.info['pid']}")
                    process.kill()
                    killed = True
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                print(f"  无权限杀死进程 {process.info['pid']}（可能需要root权限）")
            except Exception as e:
                print(f"  处理进程时出错: {e}")
        
        if not killed:
            break  # 没找到进程，退出循环
        time.sleep(1)  # 等待1秒，给进程重启的时间，下次循环再杀

# kill_processes_by_name("robot_node.py")
# kill_processes_by_name("run_env.py")

# kill_processes_by_name("launch_camera_nodes.py")

# kill_processes_by_name("convert_dataset_mp.py")

kill_processes_by_name("train.py")

# kill_processes_by_name("launch_nodes.py")