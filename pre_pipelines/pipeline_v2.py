import ee
import geemap
import os
import pandas as pd
import rasterio
import numpy as np
from sklearn.decomposition import PCA
from PIL import Image


# 配置
YEAR = 2017
SCALE = 10
BUFFER_METERS = 500

EXCEL_PATH = "pond_location_wgs84.xlsx"
OUTPUT_DIR = "data"
CSV_OUTPUT = "embedding_features.csv"

ee.Authenticate()
ee.Initialize(project='our-spanner-474521-n0')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 创建64维字段名
EMBEDDING_COLUMNS = [f"A{str(i).zfill(2)}" for i in range(64)]


# 下载 embedding
def download_embedding(name, lat, lon, folder):
    print(f"[Embedding] {name}")

    start = ee.Date(f"{YEAR}-01-01")
    end = start.advance(1, "year")

    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(BUFFER_METERS).bounds()

    collection = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL") \
        .filterDate(start, end) \
        .filterBounds(point)

    image = collection.mosaic()

    out_path = os.path.join(folder, "embedding.tif")

    geemap.ee_export_image(
        image,
        filename=out_path,
        scale=SCALE,
        region=region,
        file_per_band=False
    )

    return out_path

def save_visualizations(tif_path, folder):
    with rasterio.open(tif_path) as src:
        img = src.read()

    bands, H, W = img.shape

    # PCA RGB
    img_reshaped = img.reshape(bands, -1).T
    pca = PCA(n_components=3)
    img_pca = pca.fit_transform(img_reshaped)
    img_rgb = img_pca.reshape(H, W, 3)

    img_rgb = (img_rgb - img_rgb.min()) / (img_rgb.max() - img_rgb.min())
    img_rgb_uint8 = (img_rgb * 255).astype(np.uint8)

    Image.fromarray(img_rgb_uint8).save(
        os.path.join(folder, "embedding_pca.png")
    )


# 提取64维 embedding（区域平均）
def extract_embedding_vector(tif_path):
    with rasterio.open(tif_path) as src:
        img = src.read()  # (64, H, W)

    bands, H, W = img.shape
    pixels = img.reshape(bands, -1).T

    # 去除无效值
    pixels = pixels[~np.isnan(pixels).any(axis=1)]

    if len(pixels) == 0:
        return np.zeros(64)

    # 核心：区域平均 → 一个64维向量
    vector = pixels.mean(axis=0)

    return vector

def main():
    df = pd.read_excel(EXCEL_PATH)

    results = []

    for _, row in df.iterrows():
        name = str(row["sample"])
        lat = float(row["Y"])
        lon = float(row["X"])

        print(f"\n=== Processing {name} ===")

        folder = os.path.join(OUTPUT_DIR, name)
        os.makedirs(folder, exist_ok=True)

        # 下载 embedding
        embedding_tif = download_embedding(name, lat, lon, folder)

        # 生成可视化
        save_visualizations(embedding_tif, folder)

        # 提取64维向量
        vector = extract_embedding_vector(embedding_tif)

        # 拼接 CSV 行
        row_data = {
            "Name": name,
            "Latitude": lat,
            "Longitude": lon
        }

        for i, val in enumerate(vector):
            row_data[f"A{str(i).zfill(2)}"] = val

        results.append(row_data)

    # 保存 CSV
    df_out = pd.DataFrame(results)
    df_out.to_csv(CSV_OUTPUT, index=False)

    print("\nCSV saved:", CSV_OUTPUT)


if __name__ == "__main__":
    main()