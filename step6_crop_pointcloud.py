import os
import numpy as np
import laspy
import rasterio


def get_large_tif_info(large_tif_path):
    """获取原始大图的地理变换和坐标系统"""
    with rasterio.open(large_tif_path) as src:
        return {
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height
        }


def crop_matching_las_by_mask(small_tif_path, small_tif_name, large_tif_info, original_las_dir, output_path):
    """
    根据小正射图的有效（非黑色）像素区域，精确裁剪同名点云
    """
    las_filename = f"{small_tif_name}.las"
    las_path = os.path.join(original_las_dir, las_filename)

    if not os.path.exists(las_path):
        print(f"警告：未找到与 {small_tif_name}.tif 对应的点云文件 {las_filename}")
        return False

    # 1. 读取小正射图及其有效像素掩模
    with rasterio.open(small_tif_path) as small_src:
        if small_src.crs != large_tif_info["crs"]:
            raise ValueError(f"坐标系统不一致：小图 {small_src.crs} vs 大图 {large_tif_info['crs']}")

        img_data = small_src.read()  # (bands, height, width)
        # 只要任意波段不为 0，即视为有效树冠区域（step5 中非目标区域全波段置为 0）
        valid_pixel_mask = np.any(img_data != 0, axis=0)
        if not np.any(valid_pixel_mask):
            print(f"注意：{small_tif_name}.tif 中没有有效非黑色像素，跳过")
            return False

        # 计算“地理坐标 -> 像素坐标”的逆变换矩阵
        inv_transform = ~small_src.transform
        height, width = small_src.height, small_src.width

    # 2. 读取点云并按有效像素裁剪
    with laspy.file.File(las_path, mode='r') as in_las:
        x = in_las.x
        y = in_las.y

        # 向量化计算每个点对应的像素行列号
        cols = np.floor(x * inv_transform.a + y * inv_transform.b + inv_transform.c).astype(np.int64)
        rows = np.floor(x * inv_transform.d + y * inv_transform.e + inv_transform.f).astype(np.int64)

        # 第一步：筛选落在图像宽高范围内的点
        in_bounds = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)

        # 第二步：筛选落在有效非黑色像素内的点
        mask = np.zeros(len(x), dtype=bool)
        valid_idx = np.where(in_bounds)[0]
        if len(valid_idx) > 0:
            mask[valid_idx] = valid_pixel_mask[rows[valid_idx], cols[valid_idx]]

        if not mask.any():
            print(f"注意：{las_filename} 中没有位于有效树冠区域内的点")
            return False

        # 保存裁剪结果
        out_las = laspy.file.File(output_path, mode='w', header=in_las.header)
        out_las.points = in_las.points[mask]
        out_las.close()
        return True


def batch_process(small_tifs_dir, large_tif_path, original_las_dir, output_root_dir):
    try:
        large_tif_info = get_large_tif_info(large_tif_path)
    except Exception as e:
        print(f"读取原始大图失败：{e}")
        return

    small_tif_files = [f for f in os.listdir(small_tifs_dir) if f.lower().endswith('.tif')]
    if not small_tif_files:
        print("未找到小正射图文件")
        return

    os.makedirs(output_root_dir, exist_ok=True)

    for small_tif in small_tif_files:
        small_tif_name = os.path.splitext(small_tif)[0]
        small_tif_path = os.path.join(small_tifs_dir, small_tif)
        output_las_path = os.path.join(output_root_dir, f"{small_tif_name}.las")

        try:
            print(f"\n处理小图：{small_tif}")
            success = crop_matching_las_by_mask(
                small_tif_path=small_tif_path,
                small_tif_name=small_tif_name,
                large_tif_info=large_tif_info,
                original_las_dir=original_las_dir,
                output_path=output_las_path
            )
            if success:
                print(f"已成功按有效轮廓裁剪并保存：{output_las_path}")
        except Exception as e:
            print(f"处理 {small_tif} 时出错：{e}，跳过")


if __name__ == "__main__":
    small_tifs_directory = r"H:\baisha\2025.10.27\cailiao\Visible\edge_remove_and_connectivity_4\orthos"
    large_tif_path = r"H:\baisha\2025.10.27\cailiao\Visible\caijian_1\cropped_polygon_image.tif"
    original_las_directory = r"H:\baisha\2025.10.27\cailiao\Visible\mask_divide_2\cropped_pointclouds"
    output_root_directory = r"H:\baisha\2025.10.27\cailiao\Visible\caijianpointcloud_5"

    batch_process(
        small_tifs_dir=small_tifs_directory,
        large_tif_path=large_tif_path,
        original_las_dir=original_las_directory,
        output_root_dir=output_root_directory
    )