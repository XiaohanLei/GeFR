import numpy as np

def mat_update(prev_mat, mat):
    if np.linalg.det(mat) == 0:
        return prev_mat
    else:
        return mat


def fast_mat_inv(mat):
    ret = np.eye(4)
    ret[:3, :3] = mat[:3, :3].T
    ret[:3, 3] = -mat[:3, :3].T @ mat[:3, 3]
    return ret

def get_rotation_matrix(axis: str, angle: float) -> np.ndarray:
    """
    axis (str): rotation axis 'x', 'y', or 'z'
    angle (float): angle in degrees
    
    return:
    np.ndarray: 4x4 matrix
    """
    matrix = np.eye(4)

    angle = np.radians(angle) 
    
    if axis.lower() == 'x':
        matrix[1, 1] = np.cos(angle)
        matrix[1, 2] = -np.sin(angle)
        matrix[2, 1] = np.sin(angle)
        matrix[2, 2] = np.cos(angle)
    elif axis.lower() == 'y':
        matrix[0, 0] = np.cos(angle)
        matrix[0, 2] = np.sin(angle)
        matrix[2, 0] = -np.sin(angle)
        matrix[2, 2] = np.cos(angle)
    elif axis.lower() == 'z':
        matrix[0, 0] = np.cos(angle)
        matrix[0, 1] = -np.sin(angle)
        matrix[1, 0] = np.sin(angle)
        matrix[1, 1] = np.cos(angle)
    else:
        raise ValueError("Invalid axis. Choose 'x', 'y', or 'z'.")
    
    return matrix
