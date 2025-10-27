import numpy as np
import numpy.typing as npt

from utils import detect_template, get_rect_region

def is_eri_talking(cv_img: npt.NDArray[np.uint8]) -> bool:
    """
    Check if Eri is talking by detecting the specific template in the provided image.
    """
    dialog_name_region = get_rect_region(cv_img, 550, 1040, 100, 45)
    return detect_template(dialog_name_region, "assets/eri_name.png") is not None
