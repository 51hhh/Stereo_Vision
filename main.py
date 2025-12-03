import cv2
import time

# --- 配置参数 ---
# 摄像头设备文件路径，您的输出中是 /dev/video0, 这里改为 2
DEVICE_INDEX = 0
# 您 v4l2-ctl 输出中支持的分辨率
WIDTH = 1920
HEIGHT = 1200
# 您 v4l2-ctl 输出中支持的格式 MJPG
FOURCC_CODE = cv2.VideoWriter_fourcc('M', 'J', 'P', 'G')

# 帧率计算相关参数
FRAME_COUNT = 0         # 已处理的帧数
START_TIME = time.time() # 记录开始时间
REPORT_INTERVAL = 5     # 每隔 5 秒计算并报告一次 FPS

# 1. 打开摄像头
# cv2.CAP_V4L2 明确指定使用 V4L2 后端
cap = cv2.VideoCapture(DEVICE_INDEX, cv2.CAP_V4L2)

# 2. 设置格式、分辨率和帧率
cap.set(cv2.CAP_PROP_FOURCC, FOURCC_CODE)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
# 注意：请求 90.0 fps，实际能达到的帧率取决于硬件、USB带宽和系统负载
cap.set(cv2.CAP_PROP_FPS, 90.0) 

# 3. 检查摄像头是否成功打开
if not cap.isOpened():
    print("错误: 无法打开摄像头 /dev/video{}".format(DEVICE_INDEX))
    exit()

# 4. 打印实际设置的参数 (检查是否设置成功)
actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps_setting = cap.get(cv2.CAP_PROP_FPS)

print(f"成功打开摄像头，设备: /dev/video{DEVICE_INDEX}")
print(f"请求分辨率: {WIDTH}x{HEIGHT}， 实际分辨率: {actual_width}x{actual_height}")
print(f"请求帧率: 90.0， 实际帧率设置: {actual_fps_setting}")
print("-" * 30)

try:
    while True:
        # 5. 读取一帧图像
        ret, frame = cap.read()

        if not ret:
            print("错误: 无法读取帧，退出。")
            break

        # --- 帧率计算逻辑 ---
        FRAME_COUNT += 1
        ELAPSED_TIME = time.time() - START_TIME
        
        # 每隔 REPORT_INTERVAL 秒计算并打印一次实际帧率
        if ELAPSED_TIME >= REPORT_INTERVAL:
            actual_fps = FRAME_COUNT / ELAPSED_TIME
            print(f"实时帧率 (FPS): {actual_fps:.2f}")
            
            # 重置计数器和计时器
            FRAME_COUNT = 0
            START_TIME = time.time()
        # -------------------

        # 6. (可选) 显示图像
        # 由于分辨率较高 (1920x1200)，在 Orin NX 上显示可能会占用较多资源
        # 如果不需要显示，可以注释掉以下两行以提升性能。
        cv2.imshow('UVC Camera Feed (Press "q" to quit)', frame)

        # 7. 捕获到的图像 (NumPy 数组) 可以在此进行处理
        
        # 8. 按 'q' 键退出循环
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
finally:
    # 9. 释放摄像头和销毁所有窗口
    cap.release()
    cv2.destroyAllWindows()
    print("-" * 30)
    print("程序结束，资源已释放。")