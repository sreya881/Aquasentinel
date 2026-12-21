
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
OUTPUT_DIR = BASE_DIR / "demo_results"

def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        input("Press Enter to exit...")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("AQUASENTINEL — MARINE DEBRIS DETECTION DEMO")
    print("=" * 55)
    print(f"Model: {MODEL_PATH}")
    print(f"Device: {'NVIDIA GPU' if torch.cuda.is_available() else 'CPU'}")
    print("Choose an image in the file picker to start detection.")

    root = tk.Tk()
    root.withdraw()

    model = YOLO(str(MODEL_PATH))

    while True:
        image_path = filedialog.askopenfilename(
            title="Select an image for AquaSentinel",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )

        if not image_path:
            break

        print(f"\nAnalyzing: {image_path}")

        try:
            results = model.predict(
                source=image_path,
                imgsz=640,
                conf=0.25,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
            )

            result = results[0]
            annotated = result.plot()

            output_path = OUTPUT_DIR / f"{Path(image_path).stem}_result.jpg"
            import cv2
            if not cv2.imwrite(str(output_path), annotated):
                raise RuntimeError("Could not save the annotated image.")

            count = len(result.boxes)
            print(f"Detections: {count}")
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                class_name = result.names[class_id]
                print(f"  {class_name}: {confidence:.1%}")

            print(f"Saved result: {output_path}")

            # Display the annotated result using the default image viewer.
            import os
            os.startfile(str(output_path))

        except Exception as error:
            messagebox.showerror(
                "AquaSentinel detection error",
                str(error),
                parent=root,
            )

    root.destroy()
    print("\nDemo finished.")
    input("Press Enter to close...")

if __name__ == "__main__":
    main()
