# import necessary libraries
import numpy as np
import cv2
import os
from tqdm import tqdm
from skimage import filters
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects
from skimage.util import img_as_ubyte
from skimage.filters import gaussian
from concurrent.futures import ThreadPoolExecutor, as_completed

def detect_galaxy_bound(img):
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # otsu thresholding
    _, img_binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blur = cv2.GaussianBlur(img_binary, (31, 31), 5)
    _, img_binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # canny edge detection
    edges = cv2.Canny(img_binary, 100, 200)
    contours, _ = cv2.findContours(img_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # draw contours on the original image
    img_contours = img.copy()
    img_h, img_w = img.shape[:2]
    main_contour = None
    main_contour_index = -1
    cX = 0
    cY = 0
    min_dist = float('inf')
    for index, c in enumerate(contours):
        # print the contour position
        M = cv2.moments(c)
        
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            cv2.putText(img_contours, f"({cX}, {cY})", (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        # calculate the distance from the center of the image
        dist = np.sqrt((cX - img_w / 2) ** 2 + (cY - img_h / 2) ** 2)
        if dist < min_dist:
            min_dist = dist
            main_contour = c
            main_contour_index = index

        cv2.drawContours(img_contours, [c], -1, (255, 0, 0), 2)

    # draw the main contour in green
    cv2.drawContours(img_contours, [main_contour], -1, (0, 255, 0), 2)

    # blacken out the small contours
    mask = img_binary.copy()
    og_img = img.copy()
    cv2.drawContours(mask, [main_contour], -1, (8, 12, 10), -1)
    mask = cv2.dilate(mask, None, iterations=2)
    blur_mask = cv2.GaussianBlur(mask, (51, 51), 0)

    expanded = np.maximum(mask, blur_mask)
    blur_mask_color = cv2.cvtColor(expanded, cv2.COLOR_GRAY2BGR)

    subtracted = cv2.subtract(og_img, blur_mask_color)


    # Find bounding rectangle of the main contour and add padding
    x, y, w, h = cv2.boundingRect(main_contour)
    pad = 20  # You can adjust the padding as needed

    # Determine the size of the square
    side = max(w, h)
    # Center the square on the bounding box
    cx = x + w // 2
    cy = y + h // 2
    x1 = max(cx - side // 2 - pad, 0)
    y1 = max(cy - side // 2 - pad, 0)
    x2 = min(cx + side // 2 + pad, img.shape[1])
    y2 = min(cy + side // 2 + pad, img.shape[0])
    result = subtracted[y1:y2, x1:x2]

    # Resize the result to 128x128
    result = cv2.resize(result, (128, 128), interpolation=cv2.INTER_CUBIC)
    return result  # Return the processed image

if __name__ == "__main__":

    input_dir = os.path.join("images_gz2", "images")
    output_dir = os.path.join("images_gz2", "processed")
    os.makedirs(output_dir, exist_ok=True)

    num_images = 300000  # Adjust as needed

    def process_image(idx):
        filename = f"{idx}.jpg"
        in_path = os.path.join(input_dir, filename)
        out_path = os.path.join(output_dir, filename)
        if not os.path.exists(in_path):
            return
        img = cv2.imread(in_path)
        if img is None:
            return
        result = detect_galaxy_bound(img)
        cv2.imwrite(out_path, result)

    # choose number of threads (e.g., os.cpu_count() or a fixed number)
    max_workers = os.cpu_count() or 4
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_image, i) for i in range(1, num_images)]
        for _ in tqdm(as_completed(futures),
                      total=len(futures),
                      desc="Processing images"):
            pass