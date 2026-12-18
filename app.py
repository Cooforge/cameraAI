#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Camera AI đếm số lượng - bản Python (OpenCV + YOLO).

Tự động mở camera, nhận diện và theo dõi vật thể, đếm Vào / Ra khi cắt qua đường đếm.

Ví dụ:
    python app.py                                  # camera mặc định, đếm tất cả
    python app.py --classes person                 # chỉ đếm người
    python app.py --source video.mp4 --save out.mp4
    python app.py --classes car,motorcycle --line-dir v --line-pos 0.4 --csv log.csv

Phím tắt: q hoặc Esc = thoát, Space = tạm dừng, r = đặt lại số đếm, s = chụp ảnh.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

try:
    import cv2
except ImportError:  # được kiểm tra lại trong main()
    cv2 = None

try:
    from ultralytics import YOLO
except ImportError:  # được kiểm tra lại trong main()
    YOLO = None

YELLOW = (31, 210, 255)   # BGR - màu đường đếm
GREEN = (95, 160, 8)      # BGR - Vào
RED = (39, 63, 207)       # BGR - Ra
PALETTE = [
    (255, 178, 0), (0, 200, 120), (60, 100, 255), (255, 90, 160),
    (0, 210, 255), (180, 80, 255), (120, 220, 0), (255, 120, 40),
]


class LineCounter:
    """Đếm vật thể cắt qua một đường thẳng (ngang hoặc dọc)."""

    def __init__(self, direction: str = "h", position: float = 0.5, swap: bool = False):
        self.direction = direction
        self.position = position
        self.swap = swap
        self._side: dict[int, int] = {}

    def reset(self) -> None:
        self._side.clear()

    def line_value(self, width: int, height: int) -> float:
        return self.position * (height if self.direction == "h" else width)

    def update(self, track_id: int, cx: float, cy: float, width: int, height: int):
        """Trả về 'in', 'out' hoặc None cho vật thể có id đã cho."""
        span = height if self.direction == "h" else width
        pos = cy if self.direction == "h" else cx
        d = pos - self.position * span
        dead_zone = max(6.0, span * 0.015)  # vùng chết chống rung
        if abs(d) <= dead_zone:
            return None
        side = 1 if d > 0 else -1
        prev = self._side.get(track_id)
        self._side[track_id] = side
        if prev is None or prev == side:
            return None
        forward = side > 0  # trên -> dưới hoặc trái -> phải
        return "in" if forward != self.swap else "out"


class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.inn = 0
        self.out = 0
        self.by_class_in: Counter = Counter()
        self.by_class_out: Counter = Counter()
        self.seen_ids: set[int] = set()
        self.events: list[tuple[str, str, str, int]] = []

    def add(self, direction: str, cls_name: str, track_id: int) -> None:
        if direction == "in":
            self.inn += 1
            self.by_class_in[cls_name] += 1
        else:
            self.out += 1
            self.by_class_out[cls_name] += 1
        self.events.append((datetime.now().strftime("%Y-%m-%d %H:%M:%S"), cls_name, direction, track_id))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Camera AI đếm số lượng (OpenCV + YOLO)")
    p.add_argument("--source", default="0",
                   help="Số thứ tự camera (0, 1, ...), đường dẫn file video hoặc URL RTSP. Mặc định: 0")
    p.add_argument("--model", default="yolov8n.pt",
                   help="Trọng số YOLO (tự tải về ở lần chạy đầu). Mặc định: yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.4, help="Độ tin cậy tối thiểu từ 0 đến 1. Mặc định: 0.4")
    p.add_argument("--classes", default="",
                   help="Tên lớp cần đếm, cách nhau bằng dấu phẩy (ví dụ: person,car). Để trống là đếm tất cả")
    p.add_argument("--line-dir", choices=["h", "v"], default="h", help="h = đường ngang, v = đường dọc")
    p.add_argument("--line-pos", type=float, default=0.5, help="Vị trí đường đếm từ 0.1 đến 0.9. Mặc định: 0.5")
    p.add_argument("--swap", action="store_true", help="Đảo chiều Vào / Ra")
    p.add_argument("--no-line", action="store_true", help="Tắt đường đếm, chỉ đếm số vật thể trong khung")
    p.add_argument("--mirror", action="store_true", help="Lật gương hình ảnh (hợp với camera trước)")
    p.add_argument("--width", type=int, default=1280, help="Độ rộng yêu cầu khi mở camera")
    p.add_argument("--height", type=int, default=720, help="Độ cao yêu cầu khi mở camera")
    p.add_argument("--tracker", default="bytetrack.yaml", help="Bộ theo dõi: bytetrack.yaml hoặc botsort.yaml")
    p.add_argument("--save", default="", help="Lưu video kết quả ra file .mp4")
    p.add_argument("--csv", default="", help="Ghi nhật ký Vào / Ra ra file CSV khi kết thúc")
    p.add_argument("--no-window", action="store_true", help="Không mở cửa sổ hiển thị (chạy trên máy chủ)")
    return p.parse_args()


def camera_help() -> str:
    return (
        "Không mở được camera. Hãy kiểm tra:\n"
        "  - Camera đã được cắm và không bị ứng dụng khác chiếm dụng.\n"
        "  - Windows: Cài đặt > Quyền riêng tư > Camera > cho phép ứng dụng dành cho máy tính để bàn.\n"
        "  - macOS: Cài đặt hệ thống > Quyền riêng tư & Bảo mật > Camera > cho phép Terminal (hoặc IDE đang dùng).\n"
        "  - Thử số camera khác: python app.py --source 1"
    )


def open_source(source: str, width: int, height: int):
    """Mở camera (tự thử các số 0-3) hoặc file video / URL. Trả về (cap, is_camera)."""
    if source.isdigit():
        first = int(source)
        for index in [first] + [i for i in range(4) if i != first]:
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                ok, _ = cap.read()  # đọc thử để hệ điều hành hỏi quyền nếu cần
                if ok:
                    print(f"[OK] Đã mở camera số {index}")
                    return cap, True
            cap.release()
        return None, True
    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        print(f"[OK] Đã mở nguồn: {source}")
        return cap, False
    return None, False


def resolve_classes(arg: str, names: dict):
    """Đổi danh sách tên lớp thành id lớp. Trả về None nếu đếm tất cả."""
    if not arg.strip():
        return None
    lookup = {str(v).lower(): int(k) for k, v in names.items()}
    ids, unknown = [], []
    for raw in arg.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name in lookup:
            ids.append(lookup[name])
        else:
            unknown.append(name)
    if unknown:
        sample = ", ".join(list(lookup)[:12])
        sys.exit(f"Không có lớp: {', '.join(unknown)}. Ví dụ lớp hợp lệ: {sample}, ...")
    return ids or None


def draw_dashed_line(img, p1, p2, color, thickness=2, dash=14, gap=9):
    x1, y1 = p1
    x2, y2 = p2
    dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    if dist == 0:
        return
    steps = int(dist // (dash + gap)) + 1
    for i in range(steps):
        s = (i * (dash + gap)) / dist
        e = min((i * (dash + gap) + dash) / dist, 1.0)
        a = (int(x1 + (x2 - x1) * s), int(y1 + (y2 - y1) * s))
        b = (int(x1 + (x2 - x1) * e), int(y1 + (y2 - y1) * e))
        cv2.line(img, a, b, color, thickness)


def draw_label(img, text, x, y, bg, fg=(10, 17, 24), scale=0.55):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(x, img.shape[1] - tw - 8))
    y = max(th + base + 4, y)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 8, y), bg, -1)
    cv2.putText(img, text, (x + 4, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)


def draw_line_and_tags(img, counter: LineCounter):
    h, w = img.shape[:2]
    pos = int(counter.line_value(w, h))
    fwd, back = ("OUT", "IN") if counter.swap else ("IN", "OUT")
    col = {"IN": GREEN, "OUT": RED}
    if counter.direction == "h":
        draw_dashed_line(img, (0, pos), (w, pos), YELLOW, 2)
        draw_label(img, f"v {fwd}", 8, pos + 26, col[fwd], (255, 255, 255))
        draw_label(img, f"^ {back}", 8, pos - 6, col[back], (255, 255, 255))
    else:
        draw_dashed_line(img, (pos, 0), (pos, h), YELLOW, 2)
        draw_label(img, f"{fwd} >", pos + 8, 28, col[fwd], (255, 255, 255))
        draw_label(img, f"< {back}", max(0, pos - 70), 28, col[back], (255, 255, 255))


def draw_hud(img, now_count, stats: Stats, fps, show_line):
    parts = [f"NOW {now_count}"]
    if show_line:
        parts += [f"IN {stats.inn}", f"OUT {stats.out}"]
    parts.append(f"FPS {fps:.0f}")
    text = "   ".join(parts)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(img, (0, 0), (tw + 24, th + base + 18), (16, 23, 31), -1)
    cv2.putText(img, text, (12, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def write_csv(path: str, stats: Stats) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["thoi_gian", "doi_tuong", "huong", "id"])
        for ts, cls_name, direction, tid in stats.events:
            w.writerow([ts, cls_name, "vao" if direction == "in" else "ra", tid])
    print(f"[OK] Đã ghi nhật ký: {path}")


def main() -> None:
    args = parse_args()
    if cv2 is None or YOLO is None:
        sys.exit("Thiếu thư viện. Hãy chạy:  pip install -r requirements.txt")

    print("Đang tải mô hình YOLO (lần đầu cần Internet để tải trọng số)...")
    model = YOLO(args.model)
    class_ids = resolve_classes(args.classes, model.names)

    cap, is_camera = open_source(args.source, args.width, args.height)
    if cap is None:
        sys.exit(camera_help() if is_camera else f"Không mở được nguồn video: {args.source}")

    counter = None if args.no_line else LineCounter(args.line_dir, min(0.9, max(0.1, args.line_pos)), args.swap)
    stats = Stats()
    writer = None
    show = not args.no_window
    window = "Camera AI Counter"
    paused = False
    annotated = None
    fps = 0.0
    fails = 0
    shot_index = 0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print("Phím tắt: q / Esc = thoát | Space = tạm dừng | r = đặt lại | s = chụp ảnh")
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if is_camera:
                        fails += 1
                        if fails > 30:
                            print("Mất kết nối với camera.")
                            break
                        time.sleep(0.03)
                        continue
                    print("Đã hết video.")
                    break
                fails = 0
                t0 = time.time()
                if args.mirror:
                    frame = cv2.flip(frame, 1)

                result = model.track(frame, persist=True, conf=args.conf, classes=class_ids,
                                     tracker=args.tracker, verbose=False)[0]
                annotated = frame.copy()
                h, w = annotated.shape[:2]
                if counter is not None:
                    draw_line_and_tags(annotated, counter)

                boxes = result.boxes
                now_count = 0
                if boxes is not None and len(boxes):
                    xyxy = boxes.xyxy.cpu().numpy()
                    cls_list = boxes.cls.int().cpu().tolist()
                    conf_list = boxes.conf.cpu().tolist()
                    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(cls_list)
                    now_count = len(cls_list)
                    for (x1, y1, x2, y2), cid, cf, tid in zip(xyxy, cls_list, conf_list, ids):
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        name = str(model.names[cid])
                        color = PALETTE[cid % len(PALETTE)]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        tag = f"{name} #{tid} {cf:.0%}" if tid is not None else f"{name} {cf:.0%}"
                        draw_label(annotated, tag, x1, y1, color)
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        cv2.circle(annotated, (int(cx), int(cy)), 4, color, -1)
                        if tid is not None:
                            stats.seen_ids.add(tid)
                            if counter is not None:
                                direction = counter.update(tid, cx, cy, w, h)
                                if direction:
                                    stats.add(direction, name, tid)
                                    print(f"[{direction.upper():>3}] {name} #{tid}  (IN={stats.inn}, OUT={stats.out})")

                dt = time.time() - t0
                if dt > 0:
                    fps = fps * 0.9 + (1.0 / dt) * 0.1 if fps else 1.0 / dt
                draw_hud(annotated, now_count, stats, fps, counter is not None)

                if args.save:
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.save, fourcc, src_fps if not is_camera else 20.0, (w, h))
                    writer.write(annotated)

            if show and annotated is not None:
                cv2.imshow(window, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                elif key == ord("r"):
                    stats.reset()
                    if counter is not None:
                        counter.reset()
                    print("Đã đặt lại số đếm.")
                elif key == ord("s"):
                    shot_index += 1
                    name = f"camera-ai-{datetime.now():%Y%m%d-%H%M%S}-{shot_index}.png"
                    cv2.imwrite(name, annotated)
                    print(f"Đã lưu ảnh: {name}")
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            elif not show:
                time.sleep(0.001)
    except KeyboardInterrupt:
        print("\nĐã dừng.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[OK] Đã lưu video: {Path(args.save).resolve()}")
        if show:
            cv2.destroyAllWindows()

    print("\n=== Kết quả ===")
    if counter is not None:
        print(f"Vào: {stats.inn} | Ra: {stats.out} | Tổng lượt qua: {stats.inn + stats.out}")
        for cls_name in sorted(set(stats.by_class_in) | set(stats.by_class_out)):
            print(f"  {cls_name}: vào {stats.by_class_in[cls_name]}, ra {stats.by_class_out[cls_name]}")
    print(f"Số vật thể khác nhau đã theo dõi: {len(stats.seen_ids)}")
    if args.csv:
        write_csv(args.csv, stats)


if __name__ == "__main__":
    main()
