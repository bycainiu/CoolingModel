"""
单设备 5 分钟增量分析执行脚本
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.incremental_runner import IncrementalRunner


def main():
    runner = IncrementalRunner()
    count = runner.run()
    print(f"单设备增量分析完成，写入 {count} 条记录")


if __name__ == "__main__":
    main()
