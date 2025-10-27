import random
import time
import cv2
import numpy as np
import numpy.typing as npt
import pytesseract
import enum

from dataclasses import dataclass

from utils import get_rect_region, issue_key_press, take_screenshot, img_to_arr

class Color(enum.Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"
    UNKNOWN = "unknown"

@dataclass
class Idk:
    color: Color
    cost: int

DEFAULT_CONFIG = [
    Idk(Color.GREEN, 10),
    Idk(Color.GREEN, 8),
    Idk(Color.RED, 4),
    Idk(Color.BLUE, 4),
]

IDX_GREEN = 1
IDX_RED = 2
IDX_BLUE = 3

@dataclass
class DetectionResult:
    current_ap: int
    total_ap: int

def detect_action_points(
    cv_img: npt.NDArray[np.uint8]
) -> DetectionResult:
    current_ap_rect = get_rect_region(cv_img, 600, 1250, 150, 120)
    _, binary_mask = cv2.threshold(cv2.cvtColor(current_ap_rect, cv2.COLOR_BGR2GRAY), 230, 255, cv2.THRESH_BINARY)
    current_ap_bw = cv2.bitwise_and(current_ap_rect, current_ap_rect, mask=binary_mask) # black background with white areas pasted on
    detected_current_ap = pytesseract.image_to_string(current_ap_bw, config="--psm 13")
    total_action_points_img = get_rect_region(cv_img, 794, 1365, 80, 40)
    _, binary_mask = cv2.threshold(cv2.cvtColor(total_action_points_img, cv2.COLOR_BGR2GRAY), 230, 255, cv2.THRESH_BINARY)
    total_ap_bw = cv2.bitwise_and(total_action_points_img, total_action_points_img, mask=binary_mask) # black background with white areas pasted on
    detected_total_ap = pytesseract.image_to_string(total_ap_bw, config="--psm 13")

    print(f"Detected current AP: {detected_current_ap}, total AP: {detected_total_ap}")
    return DetectionResult(
        current_ap=int(detected_current_ap),
        total_ap=int(detected_total_ap)
    )

def get_square_color(img_region: npt.NDArray[np.uint8]) -> Color:
    hsv = cv2.cvtColor(img_region, cv2.COLOR_BGR2HSV)

    # Colours to be detected in HSV format
    color_ranges = {
        "red": [
            (np.array([0, 100, 100]), np.array([10, 255, 255])),
            (np.array([170, 100, 100]), np.array([179, 255, 255]))
        ],
        "green": [
            (np.array([35, 100, 100]), np.array([85, 255, 255]))
        ],
        "blue": [
            (np.array([90, 100, 100]), np.array([130, 255, 255]))
        ],
    }

    detected_color = "unknown"
    max_pixel_count = 0

    for color_name, ranges in color_ranges.items():
        combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.inRange(hsv, lower, upper)
            combined_mask = cv2.bitwise_or(combined_mask, mask)

        # Count non-zero pixels (white pixels in the mask)
        pixel_count = cv2.countNonZero(combined_mask)

        # Find the most present color
        if pixel_count > max_pixel_count:
            max_pixel_count = pixel_count
            detected_color = color_name

    return Color[detected_color.upper()]

def get_shield_state(cv_img: npt.NDArray[np.uint8]) -> list[Color]:
    shield_locations = [
        (872, 362, 30, 30),
        (962, 342, 30, 30),
        (1046, 328, 30, 30),
    ]
    shield_colors: list[Color] = []
    for x, y, w, h in shield_locations:
        shield_rect = get_rect_region(cv_img, x, y, w, h)
        shield_colors.append(get_square_color(shield_rect))
    return shield_colors

def is_shareholder_meeting(cv_img: npt.NDArray[np.uint8]) -> bool:
    """
    Determines whether we're in a shareholder meeting by checking the colors of RGB squares
    above the support meter.
    """
    is_red_square = get_square_color(get_rect_region(cv_img, 220, 910, 10, 10)) == Color.RED
    is_green_square = get_square_color(get_rect_region(cv_img, 220, 1050, 10, 10)) == Color.GREEN
    is_blue_square = get_square_color(get_rect_region(cv_img, 320, 1050, 10, 10)) == Color.BLUE

    return (
        is_red_square
        and is_green_square
        and is_blue_square
    )

def switch_to_employee(current_emp_idx: int, target_idx: int) -> int:
    print(f"Switching from employee {current_emp_idx} to {target_idx}")
    # Keep moving right until we reach the target employee:
    while current_emp_idx != target_idx:
        # If index exceeds the size of TARGET_CONFIG, wrap around
        if current_emp_idx + 1 >= len(DEFAULT_CONFIG):
            current_emp_idx = 0
        else:
            current_emp_idx += 1
        issue_key_press('right')
        time.sleep(0.1)
    return current_emp_idx

def handle_shareholder_meeting():
    """
    Handles the shareholder meeting by playing the game.
    """
    print("Handling shareholder meeting...")

    current_emp_idx = 0

    cv_img = img_to_arr(take_screenshot(backend='gnome-screenshot'))
    while is_shareholder_meeting(cv_img):
        print("--- Shareholder meeting in progress ---")
        shields = get_shield_state(cv_img)

        # If all shields are UNKNOWN, we are not don't need to do anything:
        if all(shield == Color.UNKNOWN for shield in shields):
            time.sleep(0.2)
            cv_img = img_to_arr(take_screenshot(backend='gnome-screenshot'))
            continue

        trigger_cnt = 0

        # If at least one shield is GREEN, we can switch to the green employee
        if any(shield == Color.GREEN for shield in shields):
            trigger_cnt += 1
            current_emp_idx = switch_to_employee(current_emp_idx, IDX_GREEN)

        # If at least one shield is RED, we can switch to the red employee
        if any(shield == Color.RED for shield in shields):
            trigger_cnt += 1
            current_emp_idx = switch_to_employee(current_emp_idx, IDX_RED)

        # If at least one shield is BLUE, we can switch to the blue employee
        if any(shield == Color.BLUE for shield in shields):
            trigger_cnt += 1
            current_emp_idx = switch_to_employee(current_emp_idx, IDX_BLUE)

        # Debug triggered shields
        if trigger_cnt != 0:
            timestamp = int(time.time())
            rand = random.randint(0, 999999)  # Just to ensure the filename is unique
            filename = f'shareholder_meeting_shields_{timestamp}_{rand}.png'
            print(f"Saving detected shields image as {filename}, shields detected:", shields)
            cv2.imwrite(filename, cv_img)

        # Once we switched, we need to click the action button:
        print("Pressing 'e' to perform action with the current employee.")
        time.sleep(0.1)
        issue_key_press('e')

        # Wait for a bit to allow the game to process the action and update the screen
        time.sleep(0.1)
        cv_img = img_to_arr(take_screenshot(backend='gnome-screenshot'))

    timestamp = int(time.time())
    cv2.imwrite(f'shareholder_meeting_exited_debug_{timestamp}.png', cv_img)



def get_shareholder_state(cv_img: npt.NDArray[np.uint8]):

    positions = [
        (150, 470),
    ]

    rect = get_rect_region(cv_img, 150, 470, 360, 250)
    cv2.imwrite('shareholder_state.png', rect)
