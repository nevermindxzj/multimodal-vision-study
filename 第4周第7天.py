import numpy as np
from 第四周第六天 import project_point

def triangulate_point(u_left, v_left, u_right, v_right, baseline, fx, fy, p_x, p_y):
    disparity = u_left - u_right

    if disparity <= 0:
        raise ValueError(f"在本实验的相机排列下，前方点的视差应大于 0")

    z = fx * baseline / disparity
    x = (u_left - p_x) * z / fx
    y = (v_left - p_y) * z / fy

# 第一张图：u_left  = fx × X / Z       + p_x
# 第二张图：u_right = fx × (X - B) / Z + p_x

    return np.array([x,y,z])
# baseline是两个拍摄位置之间的距离， disparity是图像中同一目标相差的像素

def main():
    fx,fy = 500,500
    p_x,p_y = 320,240
    baseline = 0.2

    # 先用已知三维点模拟拍照
    point_left = np.array([0.5, 0.0, 2.0])
    right_camera_position = np.array([baseline, 0.0, 0.0])  # 相机往右走了baseline米
    point_right = point_left - right_camera_position

    u_left, v_left = project_point(point_left, fx, fy, p_x, p_y)
    u_right, v_right = project_point(point_right, fx, fy, p_x, p_y)

    print(f"左图像素：({u_left:.2f}, {v_left:.2f})")
    print(f"右图像素：({u_right:.2f}, {v_right:.2f})")
    print(f"视差：{u_left - u_right:.2f} 像素")

        # 恢复时只传入像素位置和相机参数
    recovered = triangulate_point(
        u_left, v_left, u_right, v_right, baseline, fx, fy, p_x, p_y
    )# 输出原图目标点在左相机坐标系中的位置

    print("恢复的三维点：", recovered)
    print("是否与原始点一致：", np.allclose(recovered, point_left))


if __name__ == "__main__":
    main()