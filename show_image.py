#!/usr/bin/env python3

import cv2
import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser(
        description="Display an image using OpenCV."
    )
    parser.add_argument(
        "image",
        help="Path to the image (JPG, JPEG, PNG)"
    )

    args = parser.parse_args()
    image_path = args.image

    if not os.path.isfile(image_path):
        print(f"Error: File not found: {image_path}")
        sys.exit(1)

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Could not read image.")
        sys.exit(1)

    window_name = "Image Viewer"

    # Create a resizable window
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Display image
    cv2.imshow(window_name, image)

    print("Press 'q' or close the window to exit.")

    while True:
        # Wait for keyboard input
        key = cv2.waitKey(100) & 0xFF

        # Exit if q is pressed
        if key == ord('q'):
            break

        # Exit if window is closed
        if cv2.getWindowProperty(
            window_name, cv2.WND_PROP_VISIBLE
        ) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

