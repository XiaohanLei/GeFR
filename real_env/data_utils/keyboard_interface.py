import pygame
import numpy as np

NORMAL = (128, 128, 128)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

KEY_START = pygame.K_s
KEY_CONTINUE = pygame.K_c
KEY_QUIT_RECORDING = pygame.K_q
KEY_TOGGLE = pygame.K_t
KEY_RESET = pygame.K_r


class KBReset:
    def __init__(self):
        pygame.init()
        self._screen = pygame.display.set_mode((800, 800))
        self._set_color(NORMAL)
        self._saved = False

    def update(self) -> str:
        pressed_last = self._get_pressed()
        if KEY_QUIT_RECORDING in pressed_last:
            self._set_color(RED)
            self._saved = False
            return "normal"

        if self._saved:
            return "save"

        if KEY_START in pressed_last:
            self._set_color(GREEN)
            self._saved = True
            return "start"
        
        if KEY_TOGGLE in pressed_last:
            self._set_color(BLUE)
            return "toggle"
        
        if KEY_RESET in pressed_last:
            self._set_color(WHITE)
            return "reset"


        self._set_color(NORMAL)
        return "normal"
    
    def get_wrench_command(self) -> float:
        """
        Returns constant Z-force based on key presses.
        UP Arrow: +5.0 N
        DOWN Arrow: -5.0 N
        None: 0.0 N
        """
        keys = pygame.key.get_pressed()

        user_wrench = np.zeros(6)
        
        # User requirement: Constant 5N, no accumulation
        if keys[pygame.K_UP]:
            user_wrench[2] = 1.0 # Apply to Z-axis
            return user_wrench
        if keys[pygame.K_DOWN]:
            user_wrench[2] = -1.0 # Apply to Z-axis
            return user_wrench
            
        return user_wrench

    def _get_pressed(self):
        pressed = []
        pygame.event.pump()
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                pressed.append(event.key)
        return pressed

    def _set_color(self, color):
        self._screen.fill(color)
        pygame.display.flip()


def main():
    kb = KBReset()
    while True:
        state = kb.update()
        if state == "start":
            print("start")


if __name__ == "__main__":
    main()
