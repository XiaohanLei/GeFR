# Python code to create and demo a TransformSmoother class for 4x4 SE(3) matrices.
# The class implements a sliding window and smooths translations by weighted mean
# and rotations by weighted quaternion averaging (Markley method). No external libs.

import numpy as np
from collections import deque

class TransformSmoother:
    """
    Sliding-window smoother for 4x4 SE(3) transforms.
    
    Parameters
    ----------
    window_size : int
        Number of recent transforms to keep in the sliding window.
    mode : str
        Weighting mode: 'uniform' or 'exponential' or 'custom'.
    exp_decay : float
        For 'exponential' mode, decay factor in (0,1]; larger means slower decay.
        weight for item with age k = exp_decay**k  (k=0 is the newest element)
    custom_weights : iterable or None
        If mode == 'custom', provide weights (will be normalized and matched to current window length).
    enforce_orthonormal : bool
        If True, orthonormalize resulting rotation matrix via SVD to reduce numerical drift.
    """
    def __init__(self, window_size=5, mode='uniform', exp_decay=0.8, custom_weights=None, enforce_orthonormal=True):
        assert window_size >= 1 and int(window_size) == window_size
        assert mode in ('uniform','exponential','custom')
        self.window_size = int(window_size)
        self.mode = mode
        self.exp_decay = float(exp_decay)
        self.custom_weights = None if custom_weights is None else np.array(custom_weights, dtype=float)
        self.enforce_orthonormal = enforce_orthonormal
        self._buf = deque(maxlen=self.window_size)
        self._smoothed = None

    # ------------------------ utils: quaternion <-> rotation ------------------------
    @staticmethod
    def _rot_to_quat(R):
        """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
        R = np.asarray(R, dtype=float)
        assert R.shape == (3,3)
        tr = R[0,0] + R[1,1] + R[2,2]
        if tr > 0.0:
            S = np.sqrt(tr + 1.0) * 2.0  # S=4*w
            w = 0.25 * S
            x = (R[2,1] - R[1,2]) / S
            y = (R[0,2] - R[2,0]) / S
            z = (R[1,0] - R[0,1]) / S
        else:
            if (R[0,0] > R[1,1]) and (R[0,0] > R[2,2]):
                S = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2.0
                w = (R[2,1] - R[1,2]) / S
                x = 0.25 * S
                y = (R[0,1] + R[1,0]) / S
                z = (R[0,2] + R[2,0]) / S
            elif R[1,1] > R[2,2]:
                S = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2.0
                w = (R[0,2] - R[2,0]) / S
                x = (R[0,1] + R[1,0]) / S
                y = 0.25 * S
                z = (R[1,2] + R[2,1]) / S
            else:
                S = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2.0
                w = (R[1,0] - R[0,1]) / S
                x = (R[0,2] + R[2,0]) / S
                y = (R[1,2] + R[2,1]) / S
                z = 0.25 * S
        q = np.array([w, x, y, z], dtype=float)
        # normalize to be safe
        q /= np.linalg.norm(q)
        return q

    @staticmethod
    def _quat_to_rot(q):
        """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
        q = np.asarray(q, dtype=float)
        assert q.size == 4
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        # Precompute reused products
        ww = w*w; xx = x*x; yy = y*y; zz = z*z
        wx = w*x; wy = w*y; wz = w*z
        xy = x*y; xz = x*z; yz = y*z
        R = np.array([
            [ww + xx - yy - zz, 2*(xy - wz),     2*(xz + wy)],
            [2*(xy + wz),       ww - xx + yy - zz, 2*(yz - wx)],
            [2*(xz - wy),       2*(yz + wx),     ww - xx - yy + zz]
        ], dtype=float)
        return R

    @staticmethod
    def _orthonormalize(R):
        """Fix numeric drift by projecting R to closest rotation matrix via SVD (U*V^T)."""
        U, _, Vt = np.linalg.svd(R)
        Rn = U @ Vt
        # Ensure right-handed (determinant = +1)
        if np.linalg.det(Rn) < 0:
            U[:, -1] *= -1
            Rn = U @ Vt
        return Rn

    # ------------------------ weighting ------------------------
    def _current_weights(self, n):
        if self.mode == 'uniform':
            w = np.ones(n, dtype=float)
        elif self.mode == 'exponential':
            # age 0 is newest, age n-1 is oldest
            ages = np.arange(n)[::-1]  # newest last? we want newest weight highest => ages: 0 newest
            # But deque appends right, we'll treat last element as newest. We'll construct weights accordingly below.
            # Simpler: produce weights where index i (0..n-1) corresponds to buffer order (oldest..newest)
            ages = np.arange(n-1, -1, -1)  # oldest has largest age
            w = np.array([self.exp_decay**age for age in ages], dtype=float)
        elif self.mode == 'custom':
            if self.custom_weights is None:
                raise ValueError("custom_weights must be provided for mode='custom'")
            w = np.array(self.custom_weights, dtype=float)
            if w.size != n:
                # align to current window: if more weights than needed, use the last n; if fewer, pad oldest with smallest weight
                if w.size > n:
                    w = w[-n:]
                else:
                    pad = np.full(n - w.size, np.min(w) if w.size>0 else 1.0)
                    w = np.concatenate([pad, w])
        else:
            raise RuntimeError("Unknown mode")
        w = w.astype(float)
        if np.all(w == 0):
            w = np.ones_like(w)
        return w / np.sum(w)

    # ------------------------ main smoothing ------------------------
    def add(self, T):
        """
        Add a new 4x4 transform to the window and return the current smoothed transform.
        T: array-like shape (4,4)
        """
        T = np.asarray(T, dtype=float)
        if T.shape != (4,4):
            raise ValueError("Transform must be 4x4 homogeneous matrix")
        # Optionally reproject 3x3 block to rotation by orthonormalizing quickly to reduce accumulated errors
        R = T[:3,:3]
        # If rotation is degenerate numerically, try orthonormalize
        try:
            Rn = self._orthonormalize(R) if self.enforce_orthonormal else R
        except Exception:
            Rn = R
        T2 = np.eye(4, dtype=float)
        T2[:3,:3] = Rn
        T2[:3,3]  = T[:3,3]
        self._buf.append(T2)
        self._smoothed = self._compute_smoothed()
        return self._smoothed.copy()

    def _compute_smoothed(self):
        n = len(self._buf)
        if n == 0:
            return None
        Tlist = list(self._buf)
        weights = self._current_weights(n)  # length n, oldest..newest order matches Tlist
        # translations: weighted linear average
        trans = np.stack([T[:3,3] for T in Tlist], axis=0)  # shape (n,3)
        tw = weights.reshape(-1,1)
        t_avg = np.sum(tw * trans, axis=0)
        # rotations: convert to quaternions (w,x,y,z) and weighted Markley average
        quats = np.stack([self._rot_to_quat(T[:3,:3]) for T in Tlist], axis=0)  # (n,4)
        # Ensure quaternion sign consistency (q and -q represent same rot). Choose signs to be close to first quaternion:
        ref = quats[0]
        for i in range(1, n):
            if np.dot(ref, quats[i]) < 0:
                quats[i] = -quats[i]
        # Markley: form 4x4 symmetric matrix M = sum w_i * q_i q_i^T
        M = np.zeros((4,4), dtype=float)
        for i in range(n):
            q = quats[i].reshape(4,1)
            M += weights[i] * (q @ q.T)
        # principal eigenvector of M
        vals, vecs = np.linalg.eigh(M)
        q_avg = vecs[:, np.argmax(vals)]
        q_avg = q_avg / np.linalg.norm(q_avg)
        R_avg = self._quat_to_rot(q_avg)
        if self.enforce_orthonormal:
            R_avg = self._orthonormalize(R_avg)
        T_avg = np.eye(4, dtype=float)
        T_avg[:3,:3] = R_avg
        T_avg[:3,3]  = t_avg
        return T_avg

    def get_smoothed(self):
        """Return last computed smoothed transform (or None if no data)."""
        if self._smoothed is None:
            return None
        return self._smoothed.copy()

    def clear(self):
        self._buf.clear()
        self._smoothed = None

    def __len__(self):
        return len(self._buf)


if __name__ == "__main__":
    import time
    # ------------------------ Demo / Quick test ------------------------
    def _make_transform(angle_rad=0.0, tx=0.0, ty=0.0, tz=0.0):
        """Create a transform that rotates around z by angle_rad and translates by (tx,ty,tz)."""
        c = np.cos(angle_rad); s = np.sin(angle_rad)
        Rz = np.array([[c, -s, 0],[s, c, 0],[0,0,1]], dtype=float)
        T = np.eye(4, dtype=float)
        T[:3,:3] = Rz
        T[:3,3] = np.array([tx,ty,tz], dtype=float)
        return T

    # Create smoother
    smoother = TransformSmoother(window_size=2, mode='uniform')

    # Simulate noisy incoming transforms: rotation increasing and translation noisy
    np.random.seed(0)
    angles = np.linspace(0, 0.6, 10)  # radians
    true_trans = np.array([0.5, -0.2, 0.0])
    noisy_trans_jitter = 0.05 * np.random.randn(len(angles), 3)

    print("Adding transforms and showing smoothed results:")
    for i, a in enumerate(angles):
        T = _make_transform(angle_rad=a, tx=true_trans[0] + noisy_trans_jitter[i,0],
                            ty=true_trans[1] + noisy_trans_jitter[i,1], tz=true_trans[2] + noisy_trans_jitter[i,2])
        t1 = time.time()
        Ts = smoother.add(T)
        print(time.time() - t1)
        print(f"step {i:2d} | raw yaw={a:6.3f} tx={T[0,3]:+0.3f} ty={T[1,3]:+0.3f} -> smoothed tx={Ts[0,3]:+0.3f} ty={Ts[1,3]:+0.3f} yaw_approx={np.arctan2(Ts[1,0], Ts[0,0]):+0.3f}")

    # Show final smoothed transform
    print("\nFinal smoothed transform:\n", smoother.get_smoothed())
