import os
from collections import Counter

# Tên class từ file data.yaml
class_names = ['boots', 'earmuffs', 'glasses', 'gloves', 'helmet', 'person', 'vest']

# Đường dẫn đến các thư mục chứa file .txt labels
dataset_paths = {
    'train': r'D:\ttcs\ppe-factory.v8i.yolov11\train\labels',
    'valid': r'D:\ttcs\ppe-factory.v8i.yolov11\valid\labels',
    'test':  r'D:\ttcs\ppe-factory.v8i.yolov11\test\labels'
}

def count_labels(label_dir):
    counter = Counter()
    if not os.path.exists(label_dir):
        print(f"❌ Không tìm thấy thư mục: {label_dir}")
        return counter
    for filename in os.listdir(label_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(label_dir, filename)
            with open(file_path, 'r') as f:
                for line in f:
                    if line.strip():
                        class_id = line.strip().split()[0]
                        if class_id.isdigit():
                            counter[int(class_id)] += 1
    return counter

# Thống kê cho từng tập
for split, label_path in dataset_paths.items():
    print(f"\n📁 Dataset: {split}")
    counter = count_labels(label_path)
    if counter:
        for class_id in sorted(counter):
            class_name = class_names[class_id] if class_id < len(class_names) else f"Unknown({class_id})"
            print(f"  {class_name:10s} (ID {class_id}): {counter[class_id]} instances")
        print(f"  ➤ Tổng số class xuất hiện: {len(counter)}")
    else:
        print("  ⚠ Không có dữ liệu hoặc tất cả file label rỗng.")
