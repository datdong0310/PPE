from ultralytics import YOLO
import glob
import os

# Load model với đường dẫn raw string
model = YOLO(r"D:\ttcs\ppe-factory.v8i.yolov11\best (1).pt")

# Thư mục ảnh test
test_images_folder = r"D:\ttcs\ppe-factory.v8i.yolov11\test\images"

# Lấy danh sách các ảnh .jpg
image_paths = glob.glob(os.path.join(test_images_folder, "*.jpg"))

print(f"Tìm thấy {len(image_paths)} ảnh để dự đoán.")

for img_path in image_paths:
    print(f"Đang dự đoán ảnh: {img_path}")
    results = model.predict(source=img_path, save=True, save_txt=True)
