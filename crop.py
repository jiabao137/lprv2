import cv2
import numpy as np
import os


# Parse the filename and extract the coordinates of the four vertices.
def parse_filename(filename):
    fields = filename.split("-")
    vertices_str = fields[3].split("_")  # The fourth field is the coordinates of the four vertices.
    vertices_coords = [tuple(map(int, vertex.split("&"))) for vertex in vertices_str]
    return vertices_coords


# The fourth field is the coordinates of the four vertices.
def crop_license_plate(image_path, vertices_coords, output_path):
    # Reading images
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image {image_path}")
        return

    # Extract the coordinates of the four vertices
    points = np.array(vertices_coords, dtype=np.float32)

    # The vertices are rearranged in a counter-clockwise order (top left, top right, bottom right, bottom left).
    # The order of CCPD is bottom right, bottom left, top left, top right.
    points = points[[2, 3, 0, 1]]  # Rearranged as top left, top right, bottom right, bottom left

    (tl, tr, br, bl) = points

    # Calculate the input values of w and h.
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # The corresponding coordinate position after transformation
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype=np.float32)

    # Perform perspective transformation
    M = cv2.getPerspectiveTransform(points, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    # Save the cropped license plate image
    cv2.imwrite(output_path, warped)
    print(f"License plate cropped and saved to {output_path}")


# Batch process all images in a folder
def batch_crop_license_plates(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for filename in os.listdir(input_dir):
        if filename.endswith(".jpg"):
            image_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            vertices_coords = parse_filename(filename)
            crop_license_plate(image_path, vertices_coords, output_path)


# Input and Output Directory
input_directory = r"D:\BaiduNetdiskDownload\CCPD-Dataset\CCPD-Challenge"  # Replace with your CCPD dataset path
output_directory = r"E:\PythonProject10\crop_output2"  # Replace with your output path

# Perform batch cropping
batch_crop_license_plates(input_directory, output_directory)