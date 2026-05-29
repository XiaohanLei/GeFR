import matplotlib
matplotlib.use('Agg') 

import matplotlib.pyplot as plt
from collections import deque
import numpy as np
import atexit  
import datetime 
import cv2 
import os
import signal
import threading
import queue
import time
import torch

class ForceVisualizer:
    def __init__(self, history_len=100, feature_dim=None):
        """
        Args:
            history_len: How many time steps to show.
            feature_dim: Dimension of the observation feature (for heatmap). 
                         If None, heatmap is disabled until first update.
        """
        self.history_len = history_len
        self.feature_dim = feature_dim
        
        # Shared Data Queue
        self.data_queue = queue.Queue()
        
        # Flags
        self.is_running = True
        self.is_closed = False
        
        # [FIX] Prevent double saving
        self.is_saved = False
        
        # Buffer for video saving
        self.frame_buffer = [] 
        
        # Buffer for entire trajectory features
        self.trajectory_features = []
        
        # Start the visualization worker thread
        self.thread = threading.Thread(target=self._visualization_worker, daemon=True)
        self.thread.start()

        atexit.register(self.save_video)

    def _visualization_worker(self):
        """
        Background thread for Matplotlib rendering.
        """
        # --- Data Buffers ---
        t_data = deque(maxlen=self.history_len)
        real_mag_data = deque(maxlen=self.history_len)
        pred_mag_data = deque(maxlen=self.history_len)
        human_mag_data = deque(maxlen=self.history_len)
        
        # Feature History Buffer for Real-time Heatmap
        self.feat_history = None 
        self.axes_initialized = False
        
        counter = 0

        plt.ion() 
        fig, (ax_force, ax_feat) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
        fig.canvas.manager.set_window_title('Real-time Force & Feature Monitor')
        
        # --- Plot 1: Forces ---
        ln_real, = ax_force.plot([], [], 'b-', label='Real Force', alpha=0.6)
        ln_pred, = ax_force.plot([], [], 'g--', label='Pred Force', alpha=0.8)
        ln_human, = ax_force.plot([], [], 'r-', label='Residual', linewidth=2)
        ln_thresh = ax_force.axhline(y=0, color='k', linestyle=':', alpha=0.5, label='Threshold')

        status_text = ax_force.text(0.02, 0.90, '', transform=ax_force.transAxes, 
                                    fontsize=12, fontweight='bold',
                                    bbox=dict(boxstyle="round", fc="white", ec="black", alpha=0.8))

        ax_force.set_ylim(0, 10) 
        ax_force.set_ylabel('Force (N)')
        ax_force.legend(loc='upper right')
        ax_force.grid(True)
        ax_force.set_title("Force Tracking & Intervention")

        # --- Plot 2: Feature Heatmap ---
        dummy_dim = 32 if self.feature_dim is None else self.feature_dim
        dummy_data = np.zeros((dummy_dim, self.history_len))

        # We use 'seismic' colormap: Blue (Low) -> White (Mean) -> Red (High)
        im_feat = ax_feat.imshow(dummy_data, aspect='auto', cmap='seismic', vmin=-3, vmax=3, origin='lower')
        
        ax_feat.set_xlabel('Time Window')
        ax_feat.set_ylabel('Feature Index')
        ax_feat.set_title("Normalized Feature Activation (Z-Score)")
        
        cbar = fig.colorbar(im_feat, ax=ax_feat, orientation='horizontal', pad=0.2)
        cbar.set_label('Std Dev from Mean')

        plt.show(block=False)
        
        # --- Loop ---
        while self.is_running:
            try:
                # 1. Fetch Data
                data = self.data_queue.get(timeout=0.1) 
                new_data_batch = [data]
                
                while True:
                    try:
                        new_data_batch.append(self.data_queue.get_nowait())
                    except queue.Empty:
                        break
                
                # 2. Update Buffers
                current_threshold = 0
                current_is_intervening = False
                last_human_mag = 0
                
                for item in new_data_batch:
                    real_force, pred_force, human_force_mag, is_intervening, threshold, obs_feat = item
                    
                    # Cache feature
                    self.trajectory_features.append(obs_feat)
                    
                    counter += 1
                    t_data.append(counter)
                    
                    real_mag = np.linalg.norm(real_force[:3])
                    pred_mag = np.linalg.norm(pred_force[:3])
                    
                    real_mag_data.append(real_mag)
                    pred_mag_data.append(pred_mag)
                    human_mag_data.append(human_force_mag)
                    
                    # Update Real-time Buffer
                    if self.feat_history is None:
                        dim = obs_feat.shape[0]
                        self.feat_history = np.zeros((dim, self.history_len))
                        self.axes_initialized = False 
                    
                    self.feat_history[:, :-1] = self.feat_history[:, 1:]
                    self.feat_history[:, -1] = obs_feat
                    
                    current_threshold = threshold
                    current_is_intervening = is_intervening
                    last_human_mag = human_force_mag

                # 3. Update Plots
                # -- Force --
                x_data = range(len(real_mag_data))
                ln_real.set_data(x_data, real_mag_data)
                ln_pred.set_data(x_data, pred_mag_data)
                ln_human.set_data(x_data, human_mag_data)
                ln_thresh.set_ydata([current_threshold])

                if len(real_mag_data) > 0:
                    current_max = max(max(real_mag_data), max(human_mag_data), current_threshold)
                    ax_force.set_ylim(0, current_max * 1.2) 

                if current_is_intervening:
                    status = "INTERVENTION"
                    color = 'red'
                    font_color = 'white'
                else:
                    status = "AUTONOMOUS"
                    color = 'lightgreen'
                    font_color = 'black'
                    
                status_text.set_text(f"{status}\nRes: {last_human_mag:.1f} N")
                status_text.set_bbox(dict(facecolor=color, alpha=0.8))
                status_text.set_color(font_color)

                # -- Heatmap --
                if self.feat_history is not None:
                    # Row-wise Z-Score for visualization
                    mean = np.mean(self.feat_history, axis=1, keepdims=True)
                    std = np.std(self.feat_history, axis=1, keepdims=True)
                    std[std < 1e-6] = 1e-6
                    
                    disp_data = (self.feat_history - mean) / std
                    
                    im_feat.set_data(disp_data)
                    im_feat.set_clim(vmin=-3, vmax=3)
                    
                    if not self.axes_initialized:
                        current_h, current_w = disp_data.shape
                        im_feat.set_extent([0, current_w, 0, current_h])
                        ax_feat.set_ylim(0, current_h)
                        ax_feat.set_aspect('auto') 
                        self.axes_initialized = True

                # 4. Render
                fig.canvas.draw()
                fig.canvas.flush_events()

                image_np = np.asarray(fig.canvas.buffer_rgba())
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
                self.frame_buffer.append(image_bgr)
                
            except queue.Empty:
                fig.canvas.flush_events()
                continue
            except Exception as e:
                print(f"[Visualizer Error] {e}")
                break
        
        plt.close(fig)

    def update(self, real_force, pred_force, human_force_mag, is_intervening, threshold, obs_feat):
        """
        Push data to queue.
        """
        if self.is_closed:
            return

        # Deep copy to prevent reference overwriting
        if isinstance(obs_feat, torch.Tensor):
            obs_feat_np = obs_feat.detach().cpu().numpy().flatten().copy()
        elif isinstance(obs_feat, np.ndarray):
            obs_feat_np = obs_feat.flatten().copy()
        else:
            obs_feat_np = np.array(obs_feat).flatten().copy()
        
        data = (real_force, pred_force, human_force_mag, is_intervening, threshold, obs_feat_np)
        self.data_queue.put(data)

    def save_video(self):
        # [FIX] Prevent double execution
        if self.is_closed or self.is_saved:
            return
        
        self.is_running = False 
        self.is_closed = True
        self.is_saved = True # Lock
        
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)

        # Generate Heatmaps
        self._save_similarity_heatmap()

        if len(self.frame_buffer) == 0:
            return
        
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print("\n[Visualizer] Generating video...")

        timestamp = datetime.datetime.now().strftime('%H%M%S')
        filename = f"vis_results/debug_viz_{timestamp}.mp4"
        height, width, _ = self.frame_buffer[0].shape
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(filename, fourcc, 30, (width, height))
        
        for frame in self.frame_buffer:
            out.write(frame)
            
        out.release()
        print(f"[Visualizer] Video Saved: {filename}")

    def _save_similarity_heatmap(self):
        """
        Computes and saves Cosine Similarity Matrix.
        Generates TWO plots: Raw and Centered.
        """
        if len(self.trajectory_features) < 2:
            print("[Visualizer] Not enough features for similarity matrix.")
            return

        print("[Visualizer] Computing full trajectory similarity matrix...")
        
        feats = np.array(self.trajectory_features)
        
        # --------------------------------------------------------
        # Plot 1: Raw Features (Likely High Similarity due to Anisotropy)
        # --------------------------------------------------------
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        norms[norms < 1e-6] = 1e-6
        feats_norm = feats / norms
        sim_matrix_raw = np.dot(feats_norm, feats_norm.T)
        
        # --------------------------------------------------------
        # Plot 2: Centered Features (Removing Common Mode Bias)
        # --------------------------------------------------------
        # This reveals the TRUE relative structure hidden by the large mean vector
        mean_vec = np.mean(feats, axis=0, keepdims=True)
        feats_centered = feats - mean_vec
        
        norms_centered = np.linalg.norm(feats_centered, axis=1, keepdims=True)
        norms_centered[norms_centered < 1e-6] = 1e-6
        feats_centered_norm = feats_centered / norms_centered
        sim_matrix_centered = np.dot(feats_centered_norm, feats_centered_norm.T)
        
        # --------------------------------------------------------
        # Drawing
        # --------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Ax1: Raw
        raw_min = sim_matrix_raw.min()
        im1 = ax1.imshow(sim_matrix_raw, cmap='viridis', origin='lower', vmin=raw_min, vmax=1.0)
        ax1.set_title(f"Raw Similarity\nRange: [{raw_min:.4f}, 1.0]")
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        
        # Ax2: Centered (The Truth)
        center_min = sim_matrix_centered.min()
        center_max = sim_matrix_centered.max()
        im2 = ax2.imshow(sim_matrix_centered, cmap='seismic', origin='lower', vmin=-1, vmax=1)
        ax2.set_title(f"Centered Similarity (Structure Revealed)\nRange: [{center_min:.2f}, {center_max:.2f}]")
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        
        timestamp = datetime.datetime.now().strftime('%H%M%S')
        filename = f"vis_results/similarity_analysis_{timestamp}.png"
        plt.savefig(filename, dpi=150)
        plt.close(fig)
        
        print(f"[Visualizer] Analysis Saved: {filename}")