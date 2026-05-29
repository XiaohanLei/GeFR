import matplotlib.pyplot as plt
from collections import deque
import numpy as np
import atexit  
import datetime 
import cv2 
import os
import signal

class ForceVisualizer:
    def __init__(self, history_len=100, pause_time=0.001):
        self.history_len = history_len
        self.pause_time = pause_time
        
        # Data buffers
        self.t_data = deque(maxlen=history_len)
        self.real_mag_data = deque(maxlen=history_len)
        self.pred_mag_data = deque(maxlen=history_len)
        self.human_mag_data = deque(maxlen=history_len)
        self.counter = 0


        self.frame_buffer = [] # 
        self.is_closed = False

        # Setup Plot
        plt.ion() # Interactive mode on
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self.fig.canvas.manager.set_window_title('Real-time Force Monitor')
        
        # Lines
        self.ln_real, = self.ax.plot([], [], 'b-', label='Real Force (Sensor)', alpha=0.6)
        self.ln_pred, = self.ax.plot([], [], 'g--', label='Pred Force (Policy)', alpha=0.8)
        self.ln_human, = self.ax.plot([], [], 'r-', label='Human Force (Residual)', linewidth=2)
        
        # Threshold Line (static)
        self.ln_thresh = self.ax.axhline(y=0, color='k', linestyle=':', alpha=0.5, label='Threshold')

        # Status Text
        self.status_text = self.ax.text(0.02, 0.95, '', transform=self.ax.transAxes, 
                                        fontsize=12, fontweight='bold',
                                        bbox=dict(boxstyle="round", fc="white", ec="black", alpha=0.8))

        self.ax.set_xlim(0, history_len)
        self.ax.set_ylim(0, 10) # Initial Y limit, will auto-scale
        self.ax.set_xlabel('Time Steps')
        self.ax.set_ylabel('Force Magnitude (N)')
        self.ax.legend(loc='upper right')
        self.ax.grid(True)
        
        plt.show(block=False)

        atexit.register(self.save_video)

    def update(self, real_force, pred_force, human_force_mag, is_intervening, threshold):
        # 1. Update Data Buffers
        self.counter += 1
        self.t_data.append(self.counter)
        
        real_mag = np.linalg.norm(real_force[:3])
        pred_mag = np.linalg.norm(pred_force[:3])
        
        self.real_mag_data.append(real_mag)
        self.pred_mag_data.append(pred_mag)
        self.human_mag_data.append(human_force_mag)

        # 2. Update Plot Lines
        x_data = range(len(self.real_mag_data))
        
        self.ln_real.set_data(x_data, self.real_mag_data)
        self.ln_pred.set_data(x_data, self.pred_mag_data)
        self.ln_human.set_data(x_data, self.human_mag_data)
        
        # Update Threshold Line
        self.ln_thresh.set_ydata([threshold])

        # 3. Dynamic Scaling (Y-axis)
        current_max = max(max(self.real_mag_data), max(self.human_mag_data), threshold)
        self.ax.set_ylim(0, current_max * 1.2) # Add 20% headroom

        # 4. Update Status Box
        if is_intervening:
            status = "STATUS: INTERVENTION (HUMAN)"
            color = 'red'
            font_color = 'white'
        else:
            status = "STATUS: AUTONOMOUS (ROBOT)"
            color = 'lightgreen'
            font_color = 'black'
            
        self.status_text.set_text(
            f"{status}\n"
            f"Residual: {human_force_mag:.2f} N\n"
            f"Threshold: {threshold} N"
        )
        self.status_text.set_bbox(dict(facecolor=color, alpha=0.8, edgecolor='black'))
        self.status_text.set_color(font_color)

        # 5. Render
        # self.fig.canvas.draw_idle()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


        image_np = np.asarray(self.fig.canvas.buffer_rgba())
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        self.frame_buffer.append(image_bgr)

    def save_video(self):

        if self.is_closed or len(self.frame_buffer) == 0:
            return
        
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        self.is_closed = True # 防止多次调用
        print("\n[Visualizer] Generating video from plot...")


        filename = f"debug.mp4"
        
        # 获取尺寸
        height, width, layers = self.frame_buffer[0].shape
        size = (width, height)
        
        # 初始化 VideoWriter (使用 mp4v 编码)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        # fps 设置为 30，或者根据你的控制频率估算，例如 10
        out = cv2.VideoWriter(filename, fourcc, 5, size)
        
        for frame in self.frame_buffer:
            out.write(frame)
            
        out.release()
        print(f"[Visualizer] Video saved successfully: {os.path.abspath(filename)}")