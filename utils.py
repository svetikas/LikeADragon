import cv2
import numpy as np
import numpy.typing as npt
import re
import subprocess
import pyscreenshot
import pyautogui as p
import time

from dataclasses import dataclass
from PIL import Image

EXPECTED_RESOLUTION = (2560, 1440)  # Expected fullscreen resolution of the game

@dataclass
class ActivityNameResult:
    window_name: str | None
    process_name1: str | None
    process_name2: str | None

def issue_key_down(key: str):
    """
    Issue a key down event using pyautogui.
    """
    p.keyDown(key)

def issue_button_press(button: str):
    """
    Issue a button press using pyautogui.
    """
    p.keyDown(button)
    time.sleep(0.01)
    p.keyUp(button)

def issue_key_press(button: str):
    """
    Issue a button press using pyautogui.
    """
    p.keyDown(button)
    time.sleep(0.01)
    p.keyUp(button)

def detect_template(
    cv_img: npt.NDArray[np.uint8],
    template_path: str,
    threshold: float = 0.8
) -> tuple[int, int, int, int] | None:
    """
    Detects the position of a template in an OpenCV image.

    :param cv_img: The OpenCV image in which to search for the template.
    :param template_path: The file path to the template image.
    :return: A tuple (x, y, width, height) if the template is found, otherwise None.
    """
    template = cv2.imread(template_path, cv2.IMREAD_COLOR)
    if template is None:
        raise ValueError(f"Could not load template image from {template_path}")

    # Get dimensions of the template
    w, h = template.shape[1], template.shape[0]
    res = cv2.matchTemplate(cv_img, template, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    if max_val >= threshold:
        h, w = template.shape[:2]
        return (max_loc[0], max_loc[1], w, h)
    return None

def get_activityname() -> ActivityNameResult | None:
    root = subprocess.Popen(['xprop', '-root', '_NET_ACTIVE_WINDOW'], stdout=subprocess.PIPE)
    stdout, stderr = root.communicate()
    m = re.search(b'^_NET_ACTIVE_WINDOW.* ([\\w]+)$', stdout)
    # If no active window, return None
    if m is None:
        return None

    window_id = m.group(1)

    windowname = None
    window = subprocess.Popen(['xprop', '-id', window_id, 'WM_NAME'], stdout=subprocess.PIPE)
    stdout, stderr = window.communicate()
    wmatch = re.match( b'WM_NAME\\(\\w+\\) = (?P<name>.+)$', stdout )
    if wmatch is not None:
        windowname = wmatch.group('name').decode( 'UTF-8' ).strip( '"' )

    processname1, processname2 = None, None
    process = subprocess.Popen(['xprop', '-id', window_id, 'WM_CLASS'], stdout=subprocess.PIPE)
    stdout, stderr = process.communicate()
    pmatch = re.match(b'WM_CLASS\\(\\w+\\) = (?P<name>.+)$', stdout)
    if pmatch is not None:
        processname1, processname2 = pmatch.group('name').decode('UTF-8').split(', ')
        processname1 = processname1.strip('"')
        processname2 = processname2.strip('"')

    return ActivityNameResult(
        window_name=windowname,
        process_name1=processname1,
        process_name2=processname2
    )

def take_screenshot(backend: str = "mss") -> Image:
    screenshot = pyscreenshot.grab(backend=backend, childprocess=False)
    if screenshot.size != EXPECTED_RESOLUTION:
        raise ValueError(
            f"Screenshot resolution {screenshot.size} does not match expected resolution {EXPECTED_RESOLUTION}."
        )
    return screenshot.convert('RGB')

def img_to_arr(img: Image) -> npt.NDArray[np.uint8]:
    # Convert RGB to BGR
    return np.array(img)[:, :, ::-1]

def get_rect_region(
    cv_img: npt.NDArray[np.uint8],
    x: int,
    y: int,
    w: int,
    h: int
) -> npt.NDArray[np.uint8]:
    """
    Extracts a rectangular region from the given OpenCV image.

    :param cv_img: The OpenCV image from which to extract the region.
    :param x: The x-coordinate of the top-left corner of the region.
    :param y: The y-coordinate of the top-left corner of the region.
    :param w: The width of the region.
    :param h: The height of the region.
    :return: The extracted rectangular region as a numpy array.
    """
    start_x = max(0, x)
    start_y = max(0, y)
    end_x = min(cv_img.shape[1], start_x + w)
    end_y = min(cv_img.shape[0], start_y + h)
    return cv_img[start_y:end_y, start_x:end_x]
