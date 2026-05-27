from ultralytics import YOLO

def main():
    # Load model đã huấn luyện
    model = YOLO(r'D:\ttcs\ppe-factory.v8i.yolov11\data_augment_baoho.pt')

    # Đánh giá trên tập validation
    metrics = model.val(data=r'D:\ttcs\ppe-factory.v8i.yolov11\data.yaml')

    # Lấy kết quả tổng thể
    mp, mr, map50, map = metrics.box.mean_results()

    # In kết quả tổng thể
    print("\n📊 Đánh giá mô hình trên tập validation:")
    print(f"Precision (mean):  {mp:.4f}")
    print(f"Recall (mean):     {mr:.4f}")
    print(f"mAP@0.5:           {map50:.4f}")
    print(f"mAP@0.5:0.95:      {map:.4f}")

    # Lấy tên class từ data.yaml
    class_names = ['boots', 'earmuffs', 'glasses', 'gloves', 'helmet', 'person', 'vest']

    # In kết quả cho từng class
    print("\nĐánh giá chi tiết theo từng class:")
    for i, name in enumerate(class_names):
        p, r, ap50, ap = metrics.box.class_result(i)
        print(f"{name:<10s}  Precision: {p:.3f} | Recall: {r:.3f} | AP50: {ap50:.3f} | AP: {ap:.3f}")

if __name__ == '__main__':
    main()

