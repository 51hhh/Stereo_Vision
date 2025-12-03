import cv2
import numpy as np
import time

# ================= 配置区域 =================
# 摄像头设备索引 (请根据 ls /dev/video* 确认)
# 通常如果是两个USB口，可能是 0 和 2，或者 0 和 1
CAM_L_ID = 0
CAM_R_ID = 2  # 如果报错，尝试改为 1

# 分辨率与帧率
WIDTH = 1920
HEIGHT = 1200
FPS = 90.0

# --- 双目测距核心参数 ---
# 1. 基线 (Baseline): 两个摄像头瞳孔之间的距离 (单位: 米)
# 您之前提到的方案建议是 40cm
BASELINE_M = 0.40 

# 2. 视场角 (FOV): 您使用的是 45度
FOV_DEG = 45.0

# 3. 计算焦距 (Focal Length in Pixels)
# 公式: f = (W / 2) / tan(FOV / 2)
# f = 960 / tan(22.5) ≈ 2318
FOCAL_LENGTH_PIXEL = (WIDTH / 2) / np.tan(np.deg2rad(FOV_DEG / 2))

print(f"基线: {BASELINE_M}m, 计算焦距: {int(FOCAL_LENGTH_PIXEL)}px")

# ===========================================

def open_camera(device_index):
    """辅助函数：配置并打开摄像头"""
    cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
    # 强制 MJPG 以节省带宽
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    
    if not cap.isOpened():
        print(f"Error: 无法打开摄像头 index {device_index}")
        return None
    return cap

def detect_ball(image):
    """
    简单的排球检测算法 (基于亮度阈值 + 轮廓)
    返回: (x, y, radius) 或 None
    注意: 实际场景中可能需要改为 HSV 颜色检测或 YOLO
    """
    # 1. 转灰度
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 2. 阈值处理 (假设排球是白色的，背景较暗)
    # threshold 值需要根据现场光照调整，比如 200
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    
    # 3. 找轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
        
    # 4. 找到最大的轮廓 (假设最大的亮斑是球)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # 5. 过滤掉太小的噪点
    if cv2.contourArea(largest_contour) < 100:
        return None
        
    # 6. 获取最小外接圆
    ((x, y), radius) = cv2.minEnclosingCircle(largest_contour)
    
    return int(x), int(y), int(radius)

def main():
    print("正在初始化双目系统...")
    cap_l = open_camera(CAM_L_ID)
    cap_r = open_camera(CAM_R_ID)

    if not cap_l or not cap_r:
        print("初始化失败，请检查摄像头连接")
        return

    print("双目启动成功。按 'q' 退出。")
    print("------------------------------------------------")
    
    frame_count = 0
    start_time = time.time()

    try:
        while True:
            # --- 1. 同步抓取 (Software Sync) ---
            # 先 grab 再 retrieve 可以减小左右眼的时间差
            cap_l.grab()
            cap_r.grab()
            
            ret_l, frame_l = cap_l.retrieve()
            ret_r, frame_r = cap_r.retrieve()

            if not ret_l or not ret_r:
                print("丢帧...")
                continue

            # --- 2. 目标检测 ---
            # 这一步在 1920x1200 上跑比较耗时，如果是 Jetson 可以用 GPU 加速
            ball_l = detect_ball(frame_l)
            ball_r = detect_ball(frame_r)
            
            # --- 3. 测距计算 ---
            depth_text = "Searching..."
            
            if ball_l and ball_r:
                xl, yl, rl = ball_l
                xr, yr, rr = ball_r
                
                # [极线对齐检查]
                # 理想情况下，左右眼的球心 y 坐标应该相同
                # 如果偏差太大(例如 > 50像素)，说明误匹配或者摄像头没对齐
                if abs(yl - yr) < 100: 
                    # --- 核心公式 ---
                    # 视差 d = x_left - x_right
                    disparity = xl - xr
                    
                    # 防止除以0，且视差必须为正 (物体在前方)
                    if disparity > 0:
                        # Z = (f * B) / d
                        distance_m = (FOCAL_LENGTH_PIXEL * BASELINE_M) / disparity
                        depth_text = f"Dist: {distance_m:.2f} m"
                        
                        # 在图上画出来
                        cv2.circle(frame_l, (xl, yl), rl, (0, 255, 0), 2)
                        cv2.circle(frame_l, (xl, yl), 5, (0, 0, 255), -1)
                        cv2.putText(frame_l, depth_text, (xl - 50, yl - 20), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        
                        cv2.circle(frame_r, (xr, yr), rr, (0, 255, 0), 2)
                    else:
                        depth_text = "Disparity Error (<0)"
                else:
                    depth_text = "Align Error (Y-axis)"

            # --- 4. 性能统计 ---
            frame_count += 1
            if frame_count % 30 == 0:
                fps_now = frame_count / (time.time() - start_time)
                print(f"FPS: {fps_now:.1f} | {depth_text}")

            # --- 5. 显示结果 ---
            # 缩小显示，不然屏幕放不下
            vis_l = cv2.resize(frame_l, (640, 400))
            vis_r = cv2.resize(frame_r, (640, 400))
            vis = np.hstack((vis_l, vis_r))
            
            cv2.putText(vis, depth_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('Stereo Vision', vis)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap_l.release()
        cap_r.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()