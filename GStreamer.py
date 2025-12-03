import cv2
import time

# --- 配置参数 ---
DEVICE_INDEX = 0
WIDTH = 1920
HEIGHT = 1200
FPS = 90.0 # GStreamer 管道中用 90

# 帧率计算相关参数
FRAME_COUNT = 0         # <--- 确保这几个变量有定义，您之前的报错信息中可能缺少它们
START_TIME = time.time()
REPORT_INTERVAL = 5

# GStreamer Pipeline:
GSTREAMER_PIPELINE = (
    f'v4l2src device=/dev/video{DEVICE_INDEX} ! '
    f'image/jpeg, width={WIDTH}, height={HEIGHT}, framerate={int(FPS)}/1 ! ' 
    'nvjpegdec ! '                                                  
    'video/x-raw(memory:NVMM) ! '
    'nvvidconv ! '                                                  
    'video/x-raw, format=BGRx ! '
    'videoconvert ! '
    'video/x-raw, format=BGR ! '
    'appsink' # <--- appsink 是将帧数据传递给 OpenCV 的关键
)

# 1. 使用 GStreamer 模式打开摄像头
# cv2.CAP_GSTREAMER 是必需的
cap = cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER) 

# 注意：使用 GStreamer Pipeline 后，下面的 cap.set() 通常是无效的，可以注释掉。
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
# cap.set(cv2.CAP_PROP_FPS, FPS) 

# 3. 检查摄像头是否成功打开
if not cap.isOpened():
    # GStreamer 失败时，经常会在终端输出详细的错误信息
    print("错误: 无法打开摄像头 /dev/video{}".format(DEVICE_INDEX))
    # 尝试打印 GStreamer 管道本身，以供调试
    print(f"GStreamer Pipeline: {GSTREAMER_PIPELINE}") 
    exit()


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