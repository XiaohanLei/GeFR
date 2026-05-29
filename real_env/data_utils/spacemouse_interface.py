import threading
import time
import numpy as np
import pyspacemouse
from typing import Tuple

# Color constants for visual feedback (if you keep the pygame window)
NORMAL = (128, 128, 128)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
WHITE = (255, 255, 255)

class SpaceMouseInterface:
    def __init__(
        self, 
        max_force: float = 10.0,  # Max force in Newtons at full push
        max_torque: float = 1.0,  # Max torque in Nm at full twist
        deadzone: float = 0.05    # Ignore small jitter
    ):
        """
        Interface for 3Dconnexion SpaceMouse to generate Wrench commands.
        Also handles button clicks for system state (Start, Reset, etc.)
        """
        self.max_force = max_force
        self.max_torque = max_torque
        self.deadzone = deadzone

        # State storage
        self._current_wrench = np.zeros(6) # [Fx, Fy, Fz, Tx, Ty, Tz]
        self._button_state = [0, 0] # usually 2 buttons


        self._prev_buttons = [0, 0] 
        self._in_reset_mode = False
        
        
        # System state flags (Logic similar to KBReset)
        self._recording = False
        self._last_state_cmd = "normal"
        
        # Try to open connection
        try:
            success = pyspacemouse.open()
            if success:
                print("SpaceMouse connected successfully.")
            else:
                print("SpaceMouse found but failed to open.")
        except Exception as e:
            print(f"Error opening SpaceMouse: {e}")
            print("Make sure pyspacemouse is installed and drivers (spacenavd) are running.")

        # Start a background thread to read mouse continuously
        # SpaceMouse needs high-frequency polling to clear the buffer
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        """Background thread to poll the device."""
        while self._running:
            try:
                # read() returns a named tuple (t, x, y, z, roll, pitch, yaw, buttons)
                # values are usually in range [-1.0, 1.0]
                state = pyspacemouse.read()
                
                # 1. Process Wrench (Analog Inputs)
                # Map SpaceMouse axes to Robot Frame
                # Usually SpaceMouse: Y is up/down on screen, Z is depth.
                # Robot Frame: Z is usually up.
                # Adjust mapping based on your physical setup.
                
                # Standard Mapping (Simple):
                # Mouse X -> Robot X (Left/Right)
                # Mouse Y -> Robot Y (Forward/Back) - depends on mounting
                # Mouse Z -> Robot Z (Up/Down) - Pulling the cap up
                
                # raw_forces = np.array([state.x, state.y, state.z])
                raw_forces = np.array([-state.y, state.x, state.z])
                raw_torques = np.array([state.pitch, state.roll, state.yaw]) # Check mapping!

                # Apply Deadzone
                raw_forces[np.abs(raw_forces) < self.deadzone] = 0.0
                raw_torques[np.abs(raw_torques) < self.deadzone] = 0.0
                
                # Scale to Physical Units
                forces = raw_forces * self.max_force
                torques = raw_torques * self.max_torque
                
                # Coordinate Transformation (Example: if you need to flip Y)
                # forces[1] = -forces[1] 

                self._current_wrench = np.concatenate([forces, torques])

                # 2. Process Buttons (Discrete Inputs)
                # state.buttons is a list like [0, 0]
                # Left Button (0): Toggle Recording/Start
                # Right Button (1): Reset/Toggle Control
                
                current_btn0 = state.buttons[0] # Left
                current_btn1 = state.buttons[1] # Right (Reset)

                if current_btn0 == 1:
                     if not self._in_reset_mode:
                        self._recording = True

                if current_btn1 == 1 and self._prev_buttons[1] == 0:
                    self._in_reset_mode = not self._in_reset_mode
                    
                    print(f"\n[Toggle] Reset Mode is now: {self._in_reset_mode}")
                    
                    if self._in_reset_mode:
                        self._recording = False

                self._prev_buttons = [current_btn0, current_btn1]

            except Exception:
                # No data ready or disconnected
                pass
            
            time.sleep(0.01) # 100Hz polling

    def update(self) -> str:
        """
        Returns the system state command (start, reset, quit, normal).
        Compatible with KBReset.update()
        """
        # Return and clear the last command (one-shot)
        cmd = self._last_state_cmd
        
        # Reset command to normal unless recording state persists
        if self._in_reset_mode:
            return "reset"
            
        if self._recording:
            return "save"
            
        return "normal"

    def get_wrench_command(self) -> np.ndarray:
        """
        Returns the current 6D wrench from the SpaceMouse.
        """
        # Return copy to avoid thread race conditions (though float array write is atomic-ish)
        return self._current_wrench.copy()
    
    def close(self):
        self._running = False
        self._thread.join()
        try:
            pyspacemouse.close()
        except:
            pass

# === Test Main ===
def main():
    sm = SpaceMouseInterface(max_force=3.0)
    print("SpaceMouse Interface Started.")
    print("Push the cap to generate force. Press Left Button to Start.")
    
    try:
        while True:
            # 1. System State
            state = sm.update()
            
            # 2. Wrench
            wrench = sm.get_wrench_command()
            
            force_mag = np.linalg.norm(wrench[:3])
            
            # if force_mag > 0.1 or state != "normal":
            print(f"\rState: {state} | F: [{wrench[0]:.2f}, {wrench[1]:.2f}, {wrench[2]:.2f}]", end="")
            
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...")
        sm.close()

if __name__ == "__main__":
    main()