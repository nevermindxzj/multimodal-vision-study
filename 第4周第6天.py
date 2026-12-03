import numpy as np

def project_point(point_camera, fx, fy, p_x, p_y):
    x,y,z = point_camera
    if z <= 0:
        raise ValueError(f"这个练习只投影相机前方的点，深度 z 必须大于 0")

    u = fx * x/z + p_x
    v = fy * y/z + p_y
    return u,v

# u = fx * X / Z + p_x     fx,fy为焦距，fx用像素表示的水平方向焦距， X/Z = 图像水平方向的像素/fx , p_x，p_y是以图像左上角为原点相机光轴与图像平面的交点
# v = fy * Y / Z + p_y

def main():
    fx , fy = 500, 500
    p_x, p_y = 320, 240

    # 实验一：左右位置和高度固定，只改变深度
    for z in [1,2,4]:
        point_camera = np.array([0.5, 0.0 , z])
        u,v = project_point(point_camera, fx, fy, p_x, p_y)
        print(f"深度为{z}米时，像素位置 ({u:.2f}, {v:.2f})")

    # 实验二：物体固定，相机向右移动 0.2 米，朝向保持不变
    point_world = np.array([0.5, 0.0, 2.0])
    camera_position = np.array([0.2, 0.0, 0.0])

    point_camera = point_world - camera_position
    u,v = project_point(point_camera, fx, fy, p_x, p_y)
    print(f"相机右移后，点的相机坐标为 {point_camera}")
    print(f"相机右移后，像素位置为 ({u:.2f}, {v:.2f})")

if __name__ == "__main__":
    main()

# 实验二如果相机还转了方向，光做减法就不够了
# point_camera = R @ (point_world - camera_position) 使用这个，也可写成下面这个

# t = -R @ camera_position
# point_camera = R @ point_world + t 
#  R是世界坐标系转到相机坐标系的旋转矩阵。
# 用世界坐标写出这三个方向的单位向量，再按“右、下、前”的顺序放进矩阵的三行。
# R = np.array([
#     right,    # 相机的右方，在世界坐标里是哪个方向
#     down,     # 相机的下方，在世界坐标里是哪个方向
#     forward,  # 相机的前方，在世界坐标里是哪个方向
# ])

#为什么仅凭“人物掩码中心向左移动了 8.44 像素”，不能确定人物实际走了多少厘米？
# 8.44 像素是人物掩码中心在画面中的位移。换算实际距离需要知道对应图像的像素焦距和人物深度。手持相机本身可能在动，人物改变姿势也会让掩码中心移动，所以仅凭这两个中心点无法确定人物走了多少厘米。
