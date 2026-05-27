import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
import os # Thêm import os để kiểm tra sự tồn tại của file

def is_overlapping(box1, box2, threshold=0.01):
    x1, y1, x2, y2 = box1
    x1_, y1_, x2_, y2_ = box2
    xi1, yi1 = max(x1, x1_), max(y1, y1_)
    xi2, yi2 = min(x2, x2_), min(y2, y2_)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2_ - x1_) * (y2_ - y1_)
    union_area = box1_area + box2_area - inter_area
    iou = inter_area / union_area if union_area > 0 else 0
    return iou > threshold

def check_gear_for_person(person_box, gear_boxes, required_gear):
    matched = {}
    for gear in gear_boxes:
        # Only check gear that are in the required list
        if gear["class"] in required_gear:
            if is_overlapping(person_box, gear["bbox"]):
                if gear["class"] not in matched:
                    matched[gear["class"]] = []
                matched[gear["class"]].append(gear)
    return matched

def predict_and_check_safety(image_path, model_path, conf_thresh=0.05, iou_thresh=0.4):
    # LƯU Ý QUAN TRỌNG: model_path trong hàm này cần được thay thế khi gọi hàm từ main.
    # Đường dẫn "/content/best (😎.pt" KHÔNG HỢP LỆ trên Windows.
    # Xem phần main bên dưới để biết cách truyền đường dẫn đúng.
    
    model = YOLO(model_path)
    results = model.predict(image_path, conf=conf_thresh, iou=iou_thresh)[0]
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    detections = []
    class_names = model.names
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = class_names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append({
            "class": label,
            "bbox": [x1, y1, x2, y2],
            "conf": conf
        })

    # DEBUG: print all detected classes
    all_classes = set(d['class'] for d in detections)
    print("All detected classes:", all_classes)

    # Get only persons from detections for safety check
    persons = [d for d in detections if d["class"] == "person"]

    # Here, keep all detections (do not filter out any class)
    gears = detections  # include all detected objects for drawing etc.

    # Define required gear for missing check
    required_gear = ["helmet", "vest", "gloves", "boots", "earmuffs"]

    alerts = []
    for person in persons:
        # Only pass detections for gear checking (filter by required gear inside the function)
        matched = check_gear_for_person(person["bbox"], gears, required_gear)
        missing = [item for item in required_gear if item not in matched or not matched[item]]
        alerts.append({
            "person": person,
            "missing": missing
        })

    # Draw results
    output_image = image.copy()
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cls = d["class"]
        conf = d["conf"]
        # Draw all boxes in blue by default
        color = (255, 0, 0)
        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 1)
        cv2.putText(output_image, f"{cls} {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Highlight persons and missing gear alerts
    for alert in alerts:
        person = alert["person"]
        x1, y1, x2, y2 = person["bbox"]
        conf = person["conf"]
        color = (0, 0, 255) if alert["missing"] else (0, 255, 0)  # Red if missing gear, green otherwise

        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 3)
        label = f"Person {conf:.2f}"
        cv2.putText(output_image, label, (x1, y1 - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if alert["missing"]:
            miss_text = "Missing: " + ", ".join(alert["missing"])
            cv2.putText(output_image, miss_text, (x1, y2 + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Show image
    plt.figure(figsize=(12, 10))
    plt.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
    plt.title("Safety Check Results")
    plt.axis('off')
    plt.show()

    for alert in alerts:
        print(f"Person at bbox {alert['person']['bbox']}: Missing Gear: {alert['missing']}")

    return output_image, alerts


if __name__ == "__main__":
    
    input_image_path = r"D:\ttcs\ppe-factory.v8i.yolov11\Video4_243_jpg.rf.4e97fc97c93c405e8cf3cb656b2c68a5.jpg"

    model_weights_path = r"D:\ttcs\ppe-factory.v8i.yolov11\data_augment_baoho.pt"

    if not os.path.exists(input_image_path):
        print(f"Lỗi: Không tìm thấy file ảnh tại đường dẫn: {input_image_path}")
        print("Vui lòng kiểm tra lại đường dẫn file ảnh.")
    elif not os.path.exists(model_weights_path):
        print(f"Lỗi: Không tìm thấy file mô hình tại đường dẫn: {model_weights_path}")
        print("Vui lòng kiểm tra lại đường dẫn file mô hình và tên file.")
    else:
        try:
            # Gọi hàm chính để thực hiện kiểm tra an toàn
            processed_image_result, alerts_list_result = predict_and_check_safety(
                image_path=input_image_path,
                model_path=model_weights_path # Truyền đường dẫn model đã sửa
                
            )

            # Bạn có thể thêm code để lưu ảnh kết quả vào một file nếu muốn
            # Ví dụ:
            # if processed_image_result is not None:
            #     output_image_save_path = "D:/ttcs/ppe-factory.v8i.yolov11/output_safety_check.jpg"
            #     cv2.imwrite(output_image_save_path, processed_image_result)
            #     print(f"\nẢnh kết quả đã được lưu tại: {output_image_save_path}")

        except FileNotFoundError as e:
            print(e) # In ra lỗi nếu không đọc được ảnh
        except Exception as e:
            print(f"Đã xảy ra lỗi không mong muốn: {e}")