#!/usr/bin/env python3
"""
简单脚本：将文件中的繁体中文转换为简体中文，并创建备份。

用法:
  python3 scripts/convert_trad_to_simp.py /absolute/path/to/data/kg/entities.tsv

依赖: opencc
"""
import argparse
import shutil
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="把文件中的繁体中文转换为简体中文（会备份原文件）")
    parser.add_argument("input", help="要处理的文件路径（绝对或相对）")
    parser.add_argument("--encoding", default="utf-8", help="文件编码，默认 utf-8")
    args = parser.parse_args()

    try:
        from opencc import OpenCC
    except Exception as e:
        print("缺少 opencc 库，请先安装：pip install opencc 或 opencc-python-reimplemented")
        raise

    p = Path(args.input)
    if not p.exists():
        print(f"文件不存在: {p}")
        sys.exit(2)

    bak = p.with_suffix(p.suffix + ".bak")
    # 创建备份（覆写已有备份）
    shutil.copyfile(p, bak)
    print(f"已创建备份: {bak}")

    cc = OpenCC('t2s')

    # 读取、转换并写回
    text = p.read_text(encoding=args.encoding)
    converted = cc.convert(text)

    if converted == text:
        print("转换后与原文相同：未检测到繁体字符或已是简体。仍会写回（与备份无异）。")

    p.write_text(converted, encoding=args.encoding)
    print(f"已将 {p} 中的繁体字符转换为简体并写回。")


if __name__ == '__main__':
    main()
