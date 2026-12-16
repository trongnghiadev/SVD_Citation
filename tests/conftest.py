"""Cấu hình chung cho pytest: thêm thư mục gốc của repo vào sys.path để `import src...` chạy được."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
