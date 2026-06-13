import os
import shutil
from tqdm.auto import tqdm

for mode in ["train", "test", "val"]:
    with open(file=f"./{mode}.txt", mode="r", encoding="utf-8") as f:
        for file in tqdm(f.readlines()):
            file = file.replace("\n", "")  # 去除换行符
            # 提取文件名，而不是完整的路径
            filename = os.path.basename(file)  
            
            # 移动图片文件
            shutil.move(src=f"./images/{filename}", dst=f"./images/{mode}/{filename}")
            
            # 移动标签文件
            label_filename = filename.replace('jpg', 'txt')
            shutil.move(src=f"./labels/{label_filename}", dst=f"./labels/{mode}/{label_filename}")
