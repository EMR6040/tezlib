"""Yollar ve sabitler. Drive klasörünü TEZ_DIR ortam değişkeniyle değiştirebilirsiniz."""
import os

D = os.environ.get("TEZ_DIR", "/content/drive/MyDrive/tez_pilot")
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
CONDS = ("clean", "missing", "conflict")
