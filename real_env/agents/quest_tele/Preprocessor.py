import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from real_env.utils.motion_utils import mat_update, fast_mat_inv, get_rotation_matrix

tip_indices = [4, 9, 14, 19, 24]
hand2inspire = np.array([
    [ 0, 0, 1, 0],
    [ 0, 1, 0, 0],
    [-1, 0, 0, 0],
    [ 0, 0, 0, 1],
])
grd_yup2grd_zup = np.array([[0, 0, -1, 0],
                            [-1, 0, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 0, 1]])
# rot_z_neg90 = np.array([[0, -1, 0, 0],
#                        [1, 0, 0, 0],
#                        [0, 0, 1, 0],
#                        [0, 0, 0, 1]])
# rot_x_neg90 = np.array([
#     [1, 0, 0, 0],
#     [0, 0, 1, 0],
#     [0, -1, 0, 0],
#     [0, 0, 0, 1]
# ])

rot_z_neg90 = get_rotation_matrix('z', 90)
rot_x_neg90 = get_rotation_matrix('x', -90)


hand2xarmeef = np.array([
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [-1, 0, 0, 0],
    [0, 0, 0, 1],
])



class VuerPreprocessor:
    def __init__(self):
        self.vuer_head_mat = np.array([[1, 0, 0, 0],
                                  [0, 1, 0, 1.5],
                                  [0, 0, 1, -0.2],
                                  [0, 0, 0, 1]])
        self.vuer_right_wrist_mat = np.array([[1, 0, 0, 0.5],
                                         [0, 1, 0, 1],
                                         [0, 0, 1, -0.5],
                                         [0, 0, 0, 1]])
        self.vuer_left_wrist_mat = np.array([[1, 0, 0, -0.5],
                                        [0, 1, 0, 1],
                                        [0, 0, 1, -0.5],
                                        [0, 0, 0, 1]])

    def process(self, tv):
        self.vuer_head_mat = mat_update(self.vuer_head_mat, tv.head_matrix.copy())
        self.vuer_right_wrist_mat = mat_update(self.vuer_right_wrist_mat, tv.right_hand.copy())
        self.vuer_left_wrist_mat = mat_update(self.vuer_left_wrist_mat, tv.left_hand.copy())

        # print(self.vuer_right_wrist_mat[:3, 3])

        # self.plot_coordinate_frames([self.vuer_head_mat , self.vuer_left_wrist_mat, self.vuer_right_wrist_mat],)

        # # change of basis
        head_mat = fast_mat_inv(rot_z_neg90) @ fast_mat_inv(rot_x_neg90) @ self.vuer_head_mat @ rot_x_neg90 @ rot_z_neg90
        right_wrist_mat = fast_mat_inv(rot_z_neg90) @ fast_mat_inv(rot_x_neg90) @ self.vuer_right_wrist_mat @ rot_x_neg90 @ rot_z_neg90
        left_wrist_mat = fast_mat_inv(rot_z_neg90) @ fast_mat_inv(rot_x_neg90) @ self.vuer_left_wrist_mat @ rot_x_neg90 @ rot_z_neg90

        # self.plot_coordinate_frames([head_mat, left_wrist_mat, right_wrist_mat],)

        hand2xarm = np.array([
            [1., 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
        ])

        reverse_xy = get_rotation_matrix('y', -90)


        rel_left_wrist_mat = left_wrist_mat @ hand2xarm
        rel_left_wrist_mat[0:3, 3] = rel_left_wrist_mat[0:3, 3] - head_mat[0:3, 3]

        rel_right_wrist_mat = right_wrist_mat @ hand2xarm
        rel_right_wrist_mat[0:3, 3] = rel_right_wrist_mat[0:3, 3] - head_mat[0:3, 3]

        # homogeneous
        left_fingers = np.concatenate([tv.left_landmarks.copy().T, np.ones((1, tv.left_landmarks.shape[0]))])
        right_fingers = np.concatenate([tv.right_landmarks.copy().T, np.ones((1, tv.right_landmarks.shape[0]))])

        # change of basis
        left_fingers = fast_mat_inv(rot_z_neg90) @ fast_mat_inv(rot_x_neg90) @ left_fingers
        right_fingers = fast_mat_inv(rot_z_neg90) @ fast_mat_inv(rot_x_neg90) @ right_fingers

        rel_left_fingers = fast_mat_inv(left_wrist_mat) @ left_fingers
        rel_right_fingers = fast_mat_inv(right_wrist_mat) @ right_fingers
        rel_left_fingers = (reverse_xy  @ rel_left_fingers)[0:3, :].T
        rel_right_fingers = (reverse_xy @ rel_right_fingers)[0:3, :].T

        return head_mat, rel_left_wrist_mat, rel_right_wrist_mat, rel_left_fingers, rel_right_fingers
    


    def plot_coordinate_frames(self, mats, labels=None, length=0.05):
        """
        在同一 3D 图中画出多个坐标系。
        - mats: list of 4x4 齐次变换矩阵（从世界系到各帧的变换）
        - labels: 可选，各帧的文字标签列表
        - length: 坐标轴箭头长度
        """
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        # 设置轴范围（根据数据自行调整）
        # ax.set_xlim([-2., 2.])
        # ax.set_ylim([-2, 2])
        # ax.set_zlim([-2, 2])
        # ax.set_xlabel('X')
        # ax.set_ylabel('Y')
        # ax.set_zlabel('Z')

        if labels is None:
            labels = [f'frame{i}' for i in range(len(mats))]

        for M, lbl in zip(mats, labels):
            origin = M[:3, 3]
            x_end = origin + M[:3, 0] * length  # X 轴方向（红）
            y_end = origin + M[:3, 1] * length  # Y 轴方向（绿）
            z_end = origin + M[:3, 2] * length  # Z 轴方向（蓝）

            # 绘制 RGB 三轴
            ax.plot([origin[0], x_end[0]], [origin[1], x_end[1]], [origin[2], x_end[2]], color='r')
            ax.plot([origin[0], y_end[0]], [origin[1], y_end[1]], [origin[2], y_end[2]], color='g')
            ax.plot([origin[0], z_end[0]], [origin[1], z_end[1]], [origin[2], z_end[2]], color='b')

            # 绘制原点
            ax.scatter(*origin, color='k', s=10)
            # 添加标签
            ax.text(*(origin + np.array([0, 0, 0.01])), lbl, fontsize=8)

        plt.title('Coordinate Frames Visualization')
        plt.tight_layout()
        plt.show()
    

    def get_hand_gesture(self, tv):
        self.vuer_right_wrist_mat = mat_update(self.vuer_right_wrist_mat, tv.right_hand.copy())
        self.vuer_left_wrist_mat = mat_update(self.vuer_left_wrist_mat, tv.left_hand.copy())

        # change of basis
        right_wrist_mat = grd_yup2grd_zup @ self.vuer_right_wrist_mat @ fast_mat_inv(grd_yup2grd_zup)
        left_wrist_mat = grd_yup2grd_zup @ self.vuer_left_wrist_mat @ fast_mat_inv(grd_yup2grd_zup)

        left_fingers = np.concatenate([tv.left_landmarks.copy().T, np.ones((1, tv.left_landmarks.shape[0]))])
        right_fingers = np.concatenate([tv.right_landmarks.copy().T, np.ones((1, tv.right_landmarks.shape[0]))])

        # change of basis
        left_fingers = grd_yup2grd_zup @ left_fingers
        right_fingers = grd_yup2grd_zup @ right_fingers

        rel_left_fingers = fast_mat_inv(left_wrist_mat) @ left_fingers
        rel_right_fingers = fast_mat_inv(right_wrist_mat) @ right_fingers
        rel_left_fingers = (hand2inspire.T @ rel_left_fingers)[0:3, :].T
        rel_right_fingers = (hand2inspire.T @ rel_right_fingers)[0:3, :].T
        all_fingers = np.concatenate([rel_left_fingers, rel_right_fingers], axis=0)

        return all_fingers

