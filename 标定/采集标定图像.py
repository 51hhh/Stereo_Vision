import cv2
import os
import time

# --- 配置 ---
CAM_L = 0
CAM_R = 2
WIDTH, HEIGHT = 1920, 1200
SAVE_DIR = "calib_data"

# 创建保存目录
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
    os.makedirs(f"{SAVE_DIR}/left")
    os.makedirs(f"{SAVE_DIR}/right")

# 打开摄像头 (使用 MJPG 保证流畅)
cap_l = cv2.VideoCapture(CAM_L, cv2.CAP_V4L2)
cap_r = cv2.VideoCapture(CAM_R, cv2.CAP_V4L2)

for cap in [cap_l, cap_r]:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

print("按 's' 保存图片，按 'q' 退出")
count = 0

while True:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()

    if not ret_l or not ret_r:
        print("摄像头读取失败")
        break

    # 显示画面 (缩小一点方便看)
    vis = cv2.hconcat([cv2.resize(frame_l, (640, 400)), cv2.resize(frame_r, (640, 400))])
    cv2.imshow('Calibration Capture', vis)

    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s'):
        # 保存图片
        cv2.imwrite(f"{SAVE_DIR}/left/image_{count:02d}.jpg", frame_l)
        cv2.imwrite(f"{SAVE_DIR}/right/image_{count:02d}.jpg", frame_r)
        print(f"已保存第 {count} 对图片")
        count += 1
        time.sleep(0.2) # 防止连拍
        
    elif key == ord('q'):
        break

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()