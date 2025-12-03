import cv2
import glob
import numpy as np

# --- 您的配置 ---
CHECKERBOARD = (9, 6) 
# 请把这里改为您真正存放图片的路径 (Left 和 Right)
IMG_DIR_L = "calib_data/left/*.jpg"
IMG_DIR_R = "calib_data/right/*.jpg"

images_l = sorted(glob.glob(IMG_DIR_L))
images_r = sorted(glob.glob(IMG_DIR_R))

print(f"按任意键查看下一对，按 'q' 退出。")
print("【重要检查】：请观察左右两张图，'红色' 的那个点，是否都在棋盘格的同一个物理角落？")

for img_path_l, img_path_r in zip(images_l, images_r):
    img_l = cv2.imread(img_path_l)
    img_r = cv2.imread(img_path_r)
    
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    ret_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD, None)
    ret_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD, None)

    if ret_l and ret_r:
        # 画出角点：颜色通常是从 红色 -> 彩虹色 -> 变化
        cv2.drawChessboardCorners(img_l, CHECKERBOARD, corners_l, ret_l)
        cv2.drawChessboardCorners(img_r, CHECKERBOARD, corners_r, ret_r)
        
        # 重点标记第一个点 (原点)
        # corners 数组的第0个元素就是原点
        pt_l = tuple(map(int, corners_l[0].ravel()))
        pt_r = tuple(map(int, corners_r[0].ravel()))
        
        cv2.circle(img_l, pt_l, 20, (0, 0, 255), -1) # 左图画大红点
        cv2.circle(img_r, pt_r, 20, (0, 0, 255), -1) # 右图画大红点

        # 拼接显示
        vis = cv2.hconcat([cv2.resize(img_l, (640, 400)), cv2.resize(img_r, (640, 400))])
        cv2.imshow('Origin Check', vis)
        
        if cv2.waitKey(0) & 0xFF == ord('q'):
            break
    else:
        print(f"Skipping frame (corners not found)")

cv2.destroyAllWindows()