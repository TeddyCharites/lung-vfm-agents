# Hướng dẫn gán nhãn xơ phổi (TN3)

Tài liệu cho sinh viên tự gán 20 ca OSIC. Không ai gán thay; nhãn là chuẩn để đánh giá.

## 0. Chuẩn bị (một lần)

```bash
uv run python data/osic_select.py                 # đã chạy: configs/splits/osic_tn3.json
uv run python scripts/make_draft_fibrosis.py      # thư mục gán nhãn + mask nháp cho 10 ca train (GPU)
```

Thư mục: `~/lung-vfm-storage/labeling/tn3/` (trong Windows Explorer: `\\wsl$\Ubuntu\home\<user>\lung-vfm-storage\labeling\tn3`).

```
labels_progress.csv          # theo dõi lát đã gán
train/<case_id>/ct.nii.gz    draft.nii.gz   (label.nii.gz do bạn lưu)
test/<case_id>/ct.nii.gz                    (label.nii.gz do bạn lưu; KHÔNG có nháp)
```

**Ca test gán từ đầu.** Không mở `draft.nii.gz` của ca train khi đang gán ca test, không chạy mô hình cho ca test.

## 1. Mở ca trong 3D Slicer

1. `File > Add Data` → chọn `ct.nii.gz`. Cửa sổ phổi: module **Volumes** → preset *CT-Lung* (W 1500, L −600).
2. Ca train: thêm `draft.nii.gz`, ở hộp thoại Add Data tick **Show Options** → **LabelMap**. Module **Data** → chuột phải
   labelmap → *Convert labelmap to segmentation node*.
3. Ca test: module **Segment Editor** → *Add* một segment mới, đặt **Source volume** là `ct`.

## 2. Quy ước nhãn

| Giá trị | Segment (đúng thứ tự) | Ý nghĩa |
|---|---|---|
| 0 | (không tô) | không xơ |
| 1 | `fibrosis` (segment thứ 1) | xơ |
| 2 | `ignore` (segment thứ 2, tùy chọn) | không chắc, bỏ qua khi học và chấm |

Thứ tự segment quyết định giá trị khi xuất: tạo `fibrosis` trước, `ignore` sau. Ca không có vùng ignore chỉ cần một segment.

Dấu hiệu tính là **xơ** (nhận định bằng mắt, nhất quán giữa các ca):

- **Tổ ong:** các nang nhỏ có thành rõ, xếp thành lớp sát màng phổi.
- **Lưới:** mạng đường mảnh đan nhau, hay ở ngoại vi và đáy phổi.
- **Giãn phế quản do co kéo:** phế quản méo, giãn trong vùng nhu mô co rút.
- **Kính mờ:** chỉ tính khi đi kèm lưới hoặc giãn phế quản co kéo trong cùng vùng. Kính mờ đơn thuần thì không tô là xơ
  (nếu phân vân, tô `ignore`).

Không tô: mạch máu, phế quản bình thường, thành ngực, xẹp phổi do trọng lực ở vùng sau thấp nếu mỏng và đều (phân vân
thì `ignore`), tim và trung thất.

Đây là quy ước thao tác cho đề tài, không phải tiêu chuẩn chẩn đoán. Nếu có bác sĩ hoặc sinh viên y, nhờ xem lại một
phần và ghi vào cột `annotator`/`note`.

## 3. Chỉ làm trên các lát đã định

Mỗi ca có khoảng 12 lát cách đều, liệt kê ở cột `slice` của `labels_progress.csv`. **Số lát đếm từ 0** theo mảng ảnh
(z). Trong Slicer, xem số lát ở module **Data Probe** (IJK, thành phần K).

Trên mỗi lát đã định: sửa (hoặc tô) **toàn bộ** vùng xơ của lát đó. Công cụ: *Paint*, *Erase*, *Scissors* (bật *Editable
area: Everywhere*, tắt *3D brush*).

## 4. Lưu

1. Module **Data** → chuột phải segmentation → *Export visible segments to binary labelmap*.
2. `File > Save` → chỉ chọn labelmap vừa xuất → đổi tên thành **`label.nii.gz`** → lưu vào đúng thư mục ca. Không lưu đè
   `ct.nii.gz`.
3. Trong `labels_progress.csv`, đổi `done` thành `1` cho từng lát **đã làm xong**, ghi `annotator`. Lát để `done=0` sẽ
   bị coi là ignore, kể cả khi mask nháp còn đó.

Lát đã kiểm tra và không có xơ vẫn đánh `done=1` (đó là nhãn "không xơ").

## 5. Kiểm tra và chuyển định dạng

```bash
uv run python scripts/tn3_to_nnunet.py    # báo lỗi nếu thiếu nhãn, sai lưới ảnh hoặc sai giá trị
```

Thời gian ước lượng trong PROMPTS: 20–40 phút mỗi ca train, ca test lâu hơn.
