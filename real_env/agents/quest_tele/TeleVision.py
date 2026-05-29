import time
from vuer import Vuer
from multiprocessing import Array, Process, Value
import numpy as np
from vuer.schemas import Hands, WebRTCStereoVideoPlane, DefaultScene
import asyncio

class OpenTeleVision:
    def __init__(self, ):

        # self.app = Vuer(host='0.0.0.0', queries=dict(grid=False), queue_len=3)
        self.app = Vuer(host='0.0.0.0', 
                        queries=dict(grid=False), 
                        queue_len=3,
                        )



        self.app.add_handler("HAND_MOVE")(self.on_hand_move)
        self.app.add_handler("CAMERA_MOVE")(self.on_cam_move)


        self.app.spawn(start=False)(self.main)

        self.left_hand_shared = Array('d', 16, lock=True)
        self.right_hand_shared = Array('d', 16, lock=True)
        self.left_landmarks_shared = Array('d', 75, lock=True)
        self.right_landmarks_shared = Array('d', 75, lock=True)
        
        self.head_matrix_shared = Array('d', 16, lock=True)
        self.aspect_shared = Value('d', 1.0, lock=True)


        self.process = Process(target=self.run)
        self.process.daemon = True
        self.process.start()


    
    def run(self):
        self.app.run()



    async def on_cam_move(self, event, session, fps=60):
        try:
            self.head_matrix_shared[:] = event.value["camera"]["matrix"]
        except:
            pass


    async def on_hand_move(self, event, session, fps=60):
        try:
            self.left_hand_shared[:] = event.value["leftHand"]
            self.left_landmarks_shared[:] = np.array(event.value["leftLandmarks"]).flatten()
        except: 
            pass

        try:
            self.right_hand_shared[:] = event.value["rightHand"]
            self.right_landmarks_shared[:] = np.array(event.value["rightLandmarks"]).flatten()
        except: 
            pass
    

    async def main(self, session, fps=60):
        # 添加 Hands 组件，开启手部数据流式传输
        session.upsert @ Hands(
            fps=fps, 
            stream=True,  # 关键：启用数据流式传输
            key="hands", 
            showLeft=True,  # 可以隐藏可视化，只传数据
            showRight=True
        )
        # 保持场景运行
        while True:
            await asyncio.sleep(1)


    @property
    def left_hand(self):
        # with self.left_hand_shared.get_lock():
        #     return np.array(self.left_hand_shared[:]).reshape(4, 4, order="F")
        return np.array(self.left_hand_shared[:]).reshape(4, 4, order="F")
        
    
    @property
    def right_hand(self):
        # with self.right_hand_shared.get_lock():
        #     return np.array(self.right_hand_shared[:]).reshape(4, 4, order="F")
        return np.array(self.right_hand_shared[:]).reshape(4, 4, order="F")
        
    
    @property
    def left_landmarks(self):
        # with self.left_landmarks_shared.get_lock():
        #     return np.array(self.left_landmarks_shared[:]).reshape(25, 3)
        return np.array(self.left_landmarks_shared[:]).reshape(25, 3)
    
    @property
    def right_landmarks(self):
        # with self.right_landmarks_shared.get_lock():
            # return np.array(self.right_landmarks_shared[:]).reshape(25, 3)
        return np.array(self.right_landmarks_shared[:]).reshape(25, 3)

    @property
    def head_matrix(self):
        # with self.head_matrix_shared.get_lock():
        #     return np.array(self.head_matrix_shared[:]).reshape(4, 4, order="F")
        return np.array(self.head_matrix_shared[:]).reshape(4, 4, order="F")

    @property
    def aspect(self):
        # with self.aspect_shared.get_lock():
            # return float(self.aspect_shared.value)
        return float(self.aspect_shared.value)

