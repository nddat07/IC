from .base import crop_image, resize_image, to_grayscale, binarize_image, morphological_process


def preprocess_for_ocr(frame, bbox):
    crop = crop_image(frame, bbox)
    if crop is None or crop.size == 0:
        return None

    resized = resize_image(crop, scale=2.0)
    gray = to_grayscale(resized)
    binary = binarize_image(gray)
    final_img = morphological_process(binary)

    return final_img