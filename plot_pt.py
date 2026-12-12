#!/usr/bin/env python3

import argparse
import torch
import numpy as np
import matplotlib

# Non-interactive backend: no Tkinter required
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import cv2


class InteractivePlot:

    def __init__(self, image):
        self.original = image
        self.image = image.copy()

        self.zoom = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.dragging = False
        self.last_x = 0
        self.last_y = 0

        self.window = "PyTorch Tensor Plot"

        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1200, 700)

        cv2.setMouseCallback(self.window, self.mouse_callback)

    def mouse_callback(self, event, x, y, flags, param):

        if event == cv2.EVENT_MOUSEWHEEL:

            if flags > 0:
                self.zoom *= 1.2
            else:
                self.zoom /= 1.2

            self.zoom = max(0.2, min(self.zoom, 10.0))

        elif event == cv2.EVENT_LBUTTONDOWN:

            self.dragging = True
            self.last_x = x
            self.last_y = y

        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:

            self.offset_x += x - self.last_x
            self.offset_y += y - self.last_y

            self.last_x = x
            self.last_y = y

        elif event == cv2.EVENT_LBUTTONUP:

            self.dragging = False

    def render(self):

        height, width = self.original.shape[:2]

        new_width = int(width * self.zoom)
        new_height = int(height * self.zoom)

        resized = cv2.resize(
            self.original,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR
        )

        canvas = np.zeros_like(self.original)

        x1 = max(0, self.offset_x)
        y1 = max(0, self.offset_y)

        x2 = min(width, self.offset_x + new_width)
        y2 = min(height, self.offset_y + new_height)

        if x2 > x1 and y2 > y1:

            sx1 = max(0, -self.offset_x)
            sy1 = max(0, -self.offset_y)

            sx2 = sx1 + (x2 - x1)
            sy2 = sy1 + (y2 - y1)

            canvas[y1:y2, x1:x2] = resized[sy1:sy2, sx1:sx2]

        cv2.imshow(self.window, canvas)

    def run(self):

        print("\nControls:")
        print("  Mouse wheel : Zoom in/out")
        print("  Left click + drag : Pan")
        print("  q : Quit")
        print("  r : Reset zoom and position\n")

        while True:

            self.render()

            key = cv2.waitKey(20) & 0xFF

            if key == ord('q'):
                break

            if key == ord('r'):
                self.zoom = 1.0
                self.offset_x = 0
                self.offset_y = 0

            try:
                if cv2.getWindowProperty(
                    self.window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

        cv2.destroyAllWindows()


def main():

    parser = argparse.ArgumentParser(
        description="Plot a PyTorch tensor using Matplotlib and OpenCV."
    )

    parser.add_argument(
        "file",
        help="Path to the .pt file"
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=8.0,
        help="Sampling frequency in Hz (default: 8)"
    )

    args = parser.parse_args()

    # Load tensor
    try:
        data = torch.load(
            args.file,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        data = torch.load(
            args.file,
            map_location="cpu"
        )

    if not isinstance(data, torch.Tensor):
        raise ValueError("The .pt file must contain a PyTorch tensor.")

    if data.ndim != 1:
        raise ValueError(
            f"Expected a 1D tensor, got shape {tuple(data.shape)}"
        )

    values = data.detach().cpu().numpy()

    # Time axis
    time = np.arange(len(values)) / args.fps

    print(f"Tensor shape: {data.shape}")
    print(f"Number of samples: {len(values)}")
    print(f"Duration: {len(values) / args.fps:.2f} seconds")

    # Generate Matplotlib figure
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(time, values, linewidth=1.2)

    ax.set_title("Temporal Score")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Score")

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    # Render figure to an image in memory
    fig.canvas.draw()

    image = np.asarray(fig.canvas.buffer_rgba())
    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGBA2BGR
    )

    plt.close(fig)

    # Display with OpenCV
    viewer = InteractivePlot(image)
    viewer.run()


if __name__ == "__main__":
    main()
