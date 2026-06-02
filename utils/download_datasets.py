"""
胃肠病变数据集下载脚本

下载以下数据集：
1. CVC-ClinicDB (612张息肉图像)
2. CVC-ColonDB (380张息肉图像)
3. ETIS-LaribPolypDB (196张息肉图像)
4. Kvasir Dataset v2 (8000+张，8类病变)

使用方法：
    conda activate yolo_medical
    python utils/download_datasets.py
"""

import os
import sys
import zipfile
import tarfile
import shutil
from pathlib import Path
from tqdm import tqdm
import urllib.request
import gdown

RAW_DATA_DIR = Path(r"E:\homework\data\raw")
PROCESSED_DIR = Path(r"E:\homework\data\processed")

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, save_path: Path, desc: str = None):
    """下载文件并显示进度条"""
    desc = desc or save_path.name
    
    class DownloadProgressBar:
        def __init__(self, total=None, desc=""):
            self.pbar = tqdm(total=total, unit='B', unit_scale=True, desc=desc)
        
        def update(self, block_num, block_size, total_size):
            if self.pbar.total is None and total_size:
                self.pbar.total = total_size
            downloaded = block_num * block_size
            self.pbar.update(downloaded - self.pbar.n)
        
        def close(self):
            self.pbar.close()
    
    progress = DownloadProgressBar(desc=desc)
    try:
        urllib.request.urlretrieve(url, str(save_path), reporthook=progress.update)
    except Exception as e:
        print(f"下载失败: {e}")
        progress.close()
        return False
    finally:
        progress.close()
    
    return True


def download_cvc_clinicdb():
    """下载 CVC-ClinicDB 数据集 (612张)"""
    print("\n" + "="*60)
    print("下载 CVC-ClinicDB 数据集")
    print("="*60)
    
    save_dir = RAW_DATA_DIR / "CVC-ClinicDB"
    if save_dir.exists() and any(save_dir.iterdir()):
        print(f"CVC-ClinicDB 已存在: {save_dir}")
        return save_dir
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("正在从 Google Drive 下载 CVC-ClinicDB...")
    
    try:
        file_id = "1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao"
        url = f"https://drive.google.com/uc?id={file_id}"
        zip_path = RAW_DATA_DIR / "CVC-ClinicDB.zip"
        
        gdown.download(url, str(zip_path), quiet=False)
        
        print("正在解压...")
        with zipfile.ZipFile(str(zip_path), 'r') as zf:
            zf.extractall(str(save_dir))
        
        zip_path.unlink()
        print(f"CVC-ClinicDB 下载完成: {save_dir}")
        return save_dir
        
    except Exception as e:
        print(f"Google Drive 下载失败，尝试备用链接...")
        print(f"请手动下载: https://www.dropbox.com/s/p5qe9eotetjnbmq/CVC-ClinicDB.rar")
        return None


def download_cvc_colondb():
    """下载 CVC-ColonDB 数据集 (380张)"""
    print("\n" + "="*60)
    print("下载 CVC-ColonDB 数据集")
    print("="*60)
    
    save_dir = RAW_DATA_DIR / "CVC-ColonDB"
    if save_dir.exists() and any(save_dir.iterdir()):
        print(f"CVC-ColonDB 已存在: {save_dir}")
        return save_dir
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("正在从 Google Drive 下载 CVC-ColonDB...")
    
    try:
        file_id = "1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb"
        url = f"https://drive.google.com/uc?id={file_id}"
        zip_path = RAW_DATA_DIR / "CVC-ColonDB.zip"
        
        gdown.download(url, str(zip_path), quiet=False)
        
        print("正在解压...")
        with zipfile.ZipFile(str(zip_path), 'r') as zf:
            zf.extractall(str(save_dir))
        
        zip_path.unlink()
        print(f"CVC-ColonDB 下载完成: {save_dir}")
        return save_dir
        
    except Exception as e:
        print(f"下载失败: {e}")
        print(f"请手动下载: http://mv.cvc.uab.es/projects/colon-qa/cvccolondb")
        return None


def download_etis():
    """下载 ETIS-LaribPolypDB 数据集 (196张)"""
    print("\n" + "="*60)
    print("下载 ETIS-LaribPolypDB 数据集")
    print("="*60)
    
    save_dir = RAW_DATA_DIR / "ETIS-LaribPolypDB"
    if save_dir.exists() and any(save_dir.iterdir()):
        print(f"ETIS-LaribPolypDB 已存在: {save_dir}")
        return save_dir
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("正在从 Google Drive 下载 ETIS-LaribPolypDB...")
    
    try:
        file_id = "1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao"
        url = f"https://drive.google.com/uc?id={file_id}"
        zip_path = RAW_DATA_DIR / "ETIS.zip"
        
        print("提示: ETIS 数据集可能需要从 Grand Challenge 平台下载")
        print(f"下载链接: https://polyp.grand-challenge.org/Etis/")
        
        return None
        
    except Exception as e:
        print(f"下载失败: {e}")
        return None


def download_kvasir_v2():
    """下载 Kvasir Dataset v2 (8000+张，8类病变)"""
    print("\n" + "="*60)
    print("下载 Kvasir Dataset v2")
    print("="*60)
    
    save_dir = RAW_DATA_DIR / "Kvasir-v2"
    if save_dir.exists() and any(save_dir.iterdir()):
        print(f"Kvasir-v2 已存在: {save_dir}")
        return save_dir
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("正在从 Simula 官方下载 Kvasir v2...")
    
    try:
        url = "https://datasets.simula.no/kvasir/data/kvasir-dataset-v2.zip"
        zip_path = RAW_DATA_DIR / "kvasir-v2.zip"
        
        if download_file(url, zip_path, "Kvasir-v2"):
            print("正在解压...")
            with zipfile.ZipFile(str(zip_path), 'r') as zf:
                zf.extractall(str(save_dir))
            zip_path.unlink()
            print(f"Kvasir-v2 下载完成: {save_dir}")
            return save_dir
        else:
            print("自动下载失败，请手动下载:")
            print("https://datasets.simula.no/kvasir/")
            return None
            
    except Exception as e:
        print(f"下载失败: {e}")
        print("请手动下载: https://datasets.simula.no/kvasir/")
        return None


def download_from_huggingface():
    """从 Hugging Face 下载息肉数据集"""
    print("\n" + "="*60)
    print("从 Hugging Face 下载息肉数据集")
    print("="*60)
    
    try:
        from datasets import load_dataset
        
        datasets_info = [
            ("debeshjha/kvasir-seg", "Kvasir-SEG"),
            ("debeshjha/cvc-clinicdb", "CVC-ClinicDB-HF"),
            ("debeshjha/cvc-colondb", "CVC-ColonDB-HF"),
            ("debeshjha/etis-laribpolypdb", "ETIS-HF"),
        ]
        
        for dataset_name, save_name in datasets_info:
            save_dir = RAW_DATA_DIR / save_name
            if save_dir.exists():
                print(f"{save_name} 已存在，跳过")
                continue
            
            print(f"\n下载 {dataset_name}...")
            try:
                dataset = load_dataset(dataset_name, trust_remote_code=True)
                save_dir.mkdir(parents=True, exist_ok=True)
                
                for split in dataset.keys():
                    split_dir = save_dir / split
                    split_dir.mkdir(exist_ok=True)
                    
                    for i, item in enumerate(tqdm(dataset[split], desc=f"保存 {split}")):
                        if 'image' in item:
                            img = item['image']
                            img.save(str(split_dir / f"{i}.jpg"))
                
                print(f"{save_name} 下载完成")
                
            except Exception as e:
                print(f"下载 {dataset_name} 失败: {e}")
        
        return True
        
    except ImportError:
        print("请先安装 datasets 库: pip install datasets")
        return False


def summarize_datasets():
    """统计已下载的数据集"""
    print("\n" + "="*60)
    print("数据集统计")
    print("="*60)
    
    datasets = {
        "Kvasir-SEG": RAW_DATA_DIR / "Kvasir-SEG",
        "CVC-ClinicDB": RAW_DATA_DIR / "CVC-ClinicDB",
        "CVC-ColonDB": RAW_DATA_DIR / "CVC-ColonDB",
        "ETIS-LaribPolypDB": RAW_DATA_DIR / "ETIS-LaribPolypDB",
        "Kvasir-v2": RAW_DATA_DIR / "Kvasir-v2",
    }
    
    total_images = 0
    print(f"\n{'数据集':<25} {'状态':<10} {'图像数量':<10}")
    print("-" * 50)
    
    for name, path in datasets.items():
        if path.exists():
            image_count = sum(1 for _ in path.rglob("*") if _.suffix.lower() in ['.jpg', '.png', '.jpeg', '.bmp'])
            total_images += image_count
            print(f"{name:<25} {'✅ 存在':<10} {image_count:<10}")
        else:
            print(f"{name:<25} {'❌ 不存在':<10} {'-':<10}")
    
    print("-" * 50)
    print(f"{'总计':<25} {'':<10} {total_images:<10}")


def main():
    print("\n" + "="*60)
    print("胃肠病变数据集下载脚本")
    print("="*60)
    print("\n将下载以下数据集:")
    print("1. CVC-ClinicDB (612张息肉图像)")
    print("2. CVC-ColonDB (380张息肉图像)")
    print("3. ETIS-LaribPolypDB (196张息肉图像)")
    print("4. Kvasir Dataset v2 (8000+张，8类病变)")
    print("\n保存路径:", RAW_DATA_DIR)
    
    print("\n开始下载...")
    
    print("\n" + "="*60)
    print("方式 1: 从 Hugging Face 下载 (推荐)")
    print("="*60)
    download_from_huggingface()
    
    print("\n" + "="*60)
    print("方式 2: 从官方源下载")
    print("="*60)
    
    download_cvc_clinicdb()
    download_cvc_colondb()
    download_etis()
    download_kvasir_v2()
    
    summarize_datasets()
    
    print("\n" + "="*60)
    print("下载完成！")
    print("="*60)
    print("\n下一步:")
    print("1. 运行数据预处理脚本整合所有数据集")
    print("2. 重新训练模型")
    print("3. 进行跨数据集验证")


if __name__ == "__main__":
    main()
