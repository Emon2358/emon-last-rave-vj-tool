import cv2
import numpy as np
import requests
import random
import os

# 環境変数からURLを取得
TOP_VIDEO_URL = os.getenv('TOP_VIDEO_URL')
BOTTOM_VIDEO_URL = os.getenv('BOTTOM_VIDEO_URL')
IMAGE_URL = os.getenv('IMAGE_URL')
OUTPUT_FILE = "output_video.mp4"

def download_file(url, filename):
    if not url:
        return False
    print(f"Downloading {filename} from {url}...")
    try:
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(filename, 'wb') as f:
                for chunk in response.iter_content(1024):
                    f.write(chunk)
            return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
    return False

def main():
    # 1. 素材のダウンロード
    print("--- Downloading Assets ---")
    if not download_file(TOP_VIDEO_URL, "top.mp4"):
        print("Error: Top video URL is required.")
        return
    
    if not download_file(BOTTOM_VIDEO_URL, "bottom.mp4"):
        print("Error: Bottom video URL is required.")
        return

    # 画像は任意 (URLがある場合のみダウンロード)
    has_image = False
    if IMAGE_URL and IMAGE_URL.strip():
        if download_file(IMAGE_URL, "overlay.png"):
            has_image = True
            print("Image downloaded successfully.")
        else:
            print("Image download failed, proceeding without image.")
    else:
        print("No image URL provided, skipping image overlay.")

    # 2. 動画の読み込み
    cap_top = cv2.VideoCapture("top.mp4")
    cap_bot = cv2.VideoCapture("bottom.mp4")

    if not cap_top.isOpened() or not cap_bot.isOpened():
        print("Error: Could not open video files.")
        return

    # 上の動画を基準にサイズなどを設定
    width = int(cap_top.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_top.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap_top.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap_top.get(cv2.CAP_PROP_FRAME_COUNT))

    # 3. 画像の準備 (ある場合のみ)
    overlay_img = None
    if has_image:
        overlay_img = cv2.imread("overlay.png", cv2.IMREAD_UNCHANGED)
        if overlay_img is not None:
            # 動画サイズに合わせてリサイズ
            overlay_img = cv2.resize(overlay_img, (width, height))
            # アルファチャンネルがない場合は追加して半透明に
            if overlay_img.shape[2] == 3:
                overlay_img = cv2.cvtColor(overlay_img, cv2.COLOR_BGR2BGRA)
                overlay_img[:, :, 3] = 128
        else:
            has_image = False # 読み込み失敗時は無効化

    # 4. 動画書き出し設定
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_FILE, fourcc, fps, (width, height))

    print(f"Processing video ({total_frames} frames)...")

    target_hue = random.randint(0, 180)
    frame_count = 0

    while True:
        # 上の動画のフレーム取得
        ret_top, frame_top = cap_top.read()
        if not ret_top:
            break # 上の動画が終わったら終了

        # 下の動画のフレーム取得 (ループ再生処理)
        ret_bot, frame_bot = cap_bot.read()
        if not ret_bot:
            cap_bot.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_bot, frame_bot = cap_bot.read()
        
        # 下の動画を上の動画のサイズに合わせる
        frame_bot = cv2.resize(frame_bot, (width, height))

        # --- クロマキー合成処理 ---
        hsv = cv2.cvtColor(frame_top, cv2.COLOR_BGR2HSV)

        # 30フレームごとに透過する色をランダムに変更
        if frame_count % 30 == 0:
            target_hue = random.randint(0, 180)

        # 特定の色（色素）範囲をマスク作成
        # 色相(H): target +- 20, 彩度(S): 50-255, 明度(V): 50-255
        lower_color = np.array([max(0, target_hue - 20), 50, 50])
        upper_color = np.array([min(180, target_hue + 20), 255, 255])
        
        # 指定した色の部分が白(255)になるマスク
        mask = cv2.inRange(hsv, lower_color, upper_color)
        mask_inv = cv2.bitwise_not(mask)

        # 上の動画：マスク部分は黒く抜く
        top_layer = cv2.bitwise_and(frame_top, frame_top, mask=mask_inv)
        
        # 下の動画：マスク部分だけ残す
        bottom_layer = cv2.bitwise_and(frame_bot, frame_bot, mask=mask)
        
        # 合成
        combined_video = cv2.add(top_layer, bottom_layer)

        # --- 画像のオーバーレイ (ある場合のみ) ---
        if has_image and overlay_img is not None:
            # アルファブレンディング
            alpha_s = overlay_img[:, :, 3] / 255.0
            alpha_l = 1.0 - alpha_s

            for c in range(0, 3):
                combined_video[:, :, c] = (alpha_s * overlay_img[:, :, c] +
                                           alpha_l * combined_video[:, :, c])

        out.write(combined_video)
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames")

    cap_top.release()
    cap_bot.release()
    out.release()
    print("Done! Video saved.")

if __name__ == "__main__":
    main()
