import cv2
import glob
import numpy as np

# --- 请修改为您实际填写的参数 ---
CHECKERBOARD = (9, 6) # 请务必确认这里是对的！
IMG_DIR = "calib_data/left/*.jpg" 

images = glob.glob(IMG_DIR)

print(f"正在检查 {len(images)} 张图片...")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 寻找角点
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret == True:
        # 画出来给您看
        cv2.drawChessboardCorners(img, CHECKERBOARD, corners, ret)
        
        # 缩小显示
        img_small = cv2.resize(img, (960, 600))
        cv2.imshow('Check Corners', img_small)
        
        print(f"图片 {fname}: 识别成功")
        
        # 按任意键看下一张，按 'q' 退出
        if cv2.waitKey(0) & 0xFF == ord('q'):
            break
    else:
        print(f"图片 {fname}: ❌ 识别失败 (可能是角点数填错了)")

cv2.destroyAllWindows()