import queue
import threading
import cv2
import numpy as np
import time
import timeit

from meeting import handle_shareholder_meeting, is_shareholder_meeting
from office import is_eri_talking
from utils import img_to_arr, get_activityname, issue_key_down, take_screenshot, detect_template, issue_button_press

WINDOW_NAME = "Yakuza: Like a Dragon"

SCAN_RATE = 1.0  # seconds

def perform_employee_care_and_start_next() -> None:
    issue_button_press('down')
    issue_button_press('e')
    issue_button_press('e')
    issue_button_press('q')
    issue_button_press('e')
    # TODO: the dialog box that appears after pressing 'q' needs to be handled
    issue_button_press('escape')
    issue_button_press('escape')
    for _ in range(3):
        issue_button_press('down')
    issue_button_press('e')

def handle_business_performance_report() -> None:
    issue_key_down('space')
    issue_button_press('e')

def handle_business_performance_result() -> float:
    issue_button_press('e')
    return 0.01

def process_in_game() -> float | None:
    start = timeit.default_timer()
    img = take_screenshot()
    cv_img = img_to_arr(img)
    print(f"Screenshot taken in {timeit.default_timer() - start:.2f} seconds")

    if is_shareholder_meeting(cv_img):
        print("Shareholder meeting detected, handling it.")
        return handle_shareholder_meeting()

    if is_eri_talking(cv_img):
        issue_button_press('e')
        print("Eri is talking, pressing 'e' to continue.")
        return 0.1

    # Store results here
    results_q = queue.Queue()

    # Define a helper function for thread target
    def run_detection(template_name: str, template_path: str):
        result = detect_template(cv_img, template_path) is not None
        results_q.put((template_name, result))

    # List of templates to check
    templates_to_check = {
        "is_landing_page_open_button": "assets/open_button.png",
        "is_landing_page_active_properties_button": "assets/active_properties_button.png",
        "business_performance_report": "assets/business_performance_report.png",
        "business_performance_result": "assets/business_performance_result.png",
        "is_employee_xp_page": "assets/exployee_earned_xp.png",
        "is_share_price_page": "assets/share_price_ranking.png",
    }

    time_start = timeit.default_timer()
    threads: list[threading.Thread] = []
    for name, path in templates_to_check.items():
        thread = threading.Thread(target=run_detection, args=(name, path))
        threads.append(thread)
        thread.start()

    # Join all threads to wait for them to complete
    for thread in threads:
        thread.join()
    print("All template detection threads have finished.", timeit.default_timer() - time_start)

    # Collect results from the queue
    detected_flags: dict[str, bool] = {}
    while not results_q.empty():
        name, result = results_q.get()
        detected_flags[name] = result

    # Now use the collected flags
    is_landing_page = (detected_flags.get("is_landing_page_open_button", False) and
                       detected_flags.get("is_landing_page_active_properties_button", False))
    business_performance_report = detected_flags.get("business_performance_report", False)
    business_performance_result = detected_flags.get("business_performance_result", False)
    is_employee_xp_page = detected_flags.get("is_employee_xp_page", False)
    is_share_price_page = detected_flags.get("is_share_price_page", False)
    
    # Debugging: Print all detected flags
    print("\n--- Detected Flags ---")
    for flag, value in detected_flags.items():
        print(f"{flag}: {value}")
    print(f"Combined is_landing_page: {is_landing_page}")
    print("----------------------\n")

    if is_landing_page:
        return perform_employee_care_and_start_next()
    
    if business_performance_report:
        return handle_business_performance_report()

    if business_performance_result:
        return handle_business_performance_result()
    
    if is_employee_xp_page:
        issue_button_press('e')
        return 0.1
    
    if is_share_price_page:
        issue_button_press('e')
        return 0.1

def main():
    while True:
        while get_activityname().window_name == WINDOW_NAME:
            scan_rate = SCAN_RATE
            try:
                res = process_in_game()
                if res is not None:
                    scan_rate = res
            except Exception as e:
                print(f"Error processing in-game: {e}")
            time.sleep(scan_rate)
        #print("Game window not found, waiting...")
        time.sleep(3)


if __name__ == "__main__":
    main()
