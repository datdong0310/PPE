import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
import os # Đảm bảo import os để xử lý đường dẫn và kiểm tra file/thư mục

def is_overlapping(box1, box2, threshold=0.01):
    """
    Kiểm tra xem hai bounding box có chồng lấn nhau không dựa trên IoU (Intersection over Union).
    """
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
    """
    Kiểm tra các thiết bị bảo hộ cá nhân (PPE) cần thiết có chồng lấn với một người không.
    Trả về một dictionary các thiết bị đã được khớp.
    """
    matched = {}
    for gear in gear_boxes:
        # Chỉ kiểm tra gear mà nằm trong danh sách yêu cầu
        if gear["class"] in required_gear:
            if is_overlapping(person_box, gear["bbox"]):
                if gear["class"] not in matched:
                    matched[gear["class"]] = []
                matched[gear["class"]].append(gear)
    return matched

def predict_and_check_safety(image_path, model_path, conf_thresh=0.05, iou_thresh=0.4):
    """
    Thực hiện phát hiện đối tượng, kiểm tra PPE và trả về ảnh đã xử lý.
    """
    try:
        model = YOLO(model_path)
    except Exception as e:
        raise RuntimeError(f"Lỗi khi tải mô hình YOLO từ '{model_path}': {e}")

    results = model.predict(image_path, conf=conf_thresh, iou=iou_thresh, verbose=False)[0] 
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Không thể đọc ảnh: {image_path}")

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

    persons = [d for d in detections if d["class"] == "person"]
    gears = detections # Giữ tất cả các phát hiện để kiểm tra overlap

    required_gear = ["helmet", "vest", "gloves", "boots", "glasses"]

    alerts = []
    for person in persons:
        matched = check_gear_for_person(person["bbox"], gears, required_gear)
        missing = [item for item in required_gear if item not in matched or not matched[item]]
        alerts.append({
            "person": person,
            "missing": missing
        })

    output_image = image.copy()
    
    # Vẽ tất cả các bounding box được phát hiện trước (màu xanh dương)
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cls = d["class"]
        conf = d["conf"]
        color = (255, 0, 0) # Màu xanh dương cho tất cả các detections ban đầu
        
        if cls == "person":
            continue

        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 1)
        cv2.putText(output_image, f"{cls} {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


    # Highlight persons and missing gear alerts
    for alert in alerts:
        person = alert["person"]
        x1, y1, x2, y2 = person["bbox"]
        conf = person["conf"]
        color = (0, 0, 255) if alert["missing"] else (0, 255, 0) # Red if missing gear, green otherwise

        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 3) # Vẽ box người dày hơn
        label = f"Person {conf:.2f}"
        cv2.putText(output_image, label, (x1, y1 - 15), # Di chuyển nhãn lên trên một chút
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if alert["missing"]:
            miss_text = "Missing: " + ", ".join(alert["missing"])
            cv2.putText(output_image, miss_text, (x1, y2 + 25), # Di chuyển nhãn cảnh báo xuống dưới box
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(output_image, "PPE OK", (x1, y2 + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


    # Hàm này sẽ trả về ảnh đã xử lý và danh sách cảnh báo
    # Việc hiển thị (plt.show) và lưu sẽ do hàm gọi xử lý
    return output_image, alerts


def process_images_in_folder(input_folder, model_path, output_folder, conf_thresh=0.05, iou_thresh=0.4):
    """
    Xử lý tất cả các ảnh trong một thư mục và lưu kết quả vào thư mục đầu ra.
    """
    if not os.path.isdir(input_folder):
        print(f"Lỗi: Thư mục đầu vào không tồn tại: {input_folder}")
        return

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Đã tạo thư mục đầu ra: {output_folder}")

    # Lọc các file ảnh hợp lệ
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    if not image_files:
        print(f"Không tìm thấy file ảnh nào trong thư mục '{input_folder}'.")
        return

    print(f"Tìm thấy {len(image_files)} ảnh trong thư mục '{input_folder}'. Bắt đầu xử lý...")

    for i, image_name in enumerate(image_files):
        image_path = os.path.join(input_folder, image_name)
        output_image_path = os.path.join(output_folder, f"processed_{image_name}")
        
        print(f"\nĐang xử lý ảnh: {image_name} ({i+1}/{len(image_files)})")
        
        try:
            processed_img, alerts = predict_and_check_safety(image_path, model_path, conf_thresh, iou_thresh)
            
            # Lưu ảnh đã xử lý
            if processed_img is not None:
                cv2.imwrite(output_image_path, processed_img)
                print(f"Đã lưu ảnh kết quả tại: {output_image_path}")
            
            # In cảnh báo ra console
            for alert in alerts:
                person_bbox_str = f"[{alert['person']['bbox'][0]}, {alert['person']['bbox'][1]}, {alert['person']['bbox'][2]}, {alert['person']['bbox'][3]}]"
                if alert["missing"]:
                    print(f"Người tại {person_bbox_str}: THIẾU {', '.join(alert['missing'])}")
                else:
                    print(f"Người tại {person_bbox_str}: ĐỦ PPE")
                    
        except FileNotFoundError as e:
            print(e)
            print(f"Bỏ qua ảnh '{image_name}'.")
        except RuntimeError as e:
            print(f"Lỗi khi tải mô hình hoặc xử lý ảnh '{image_name}': {e}")
            print(f"Bỏ qua ảnh '{image_name}'.")
        except Exception as e:
            print(f"Đã xảy ra lỗi không mong muốn khi xử lý ảnh '{image_name}': {e}")
            print(f"Bỏ qua ảnh '{image_name}'.")


if __name__ == "__main__":
    input_images_folder = r"D:\ttcs\ppe-factory.v8i.yolov11\test\images" 
    model_weights_path = r"D:\ttcs\ppe-factory.v8i.yolov11\data_augment_baoho.pt"
    output_results_folder = r"D:\ttcs\ppe-factory.v8i.yolov11\output_processed_images"

    if not os.path.exists(model_weights_path):
        print(f"Lỗi: Không tìm thấy file mô hình YOLO tại đường dẫn: {model_weights_path}")
        print("Vui lòng kiểm tra lại đường dẫn file mô hình.")
    elif not os.path.isdir(input_images_folder):
        print(f"Lỗi: Thư mục chứa ảnh đầu vào không tồn tại: {input_images_folder}")
        print("Vui lòng kiểm tra lại đường dẫn thư mục ảnh.")
    else:
        process_images_in_folder(
            input_images_folder, 
            model_weights_path, 
            output_results_folder,
            conf_thresh=0.05, 
            iou_thresh=0.4    
        )