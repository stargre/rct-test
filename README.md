# Touch-Ex 跨物体触觉验证实验

从 DIGIT 图像序列判断滑动或旋转、三档力度，再比较两次交互。完整流程只读本地 Parquet。无需 RCT、模型权重、Hugging Face 登录或联网下载。以前的 RCT 版可在 [旧提交](https://github.com/stargre/rct-test/tree/4d1ab85d8bddd22c1979f424e38779174bcf9add) 查阅。

**先看结果** · [三种子实测报告](reference/report.md) · [全部指标](reference/summary.csv) · [逐种子数据](reference/metrics.csv) · [语言对照](reference/language.csv) · [方法和判读](PROTOCOL.md)

## 1. 在已有服务器上更新

在 Ubuntu 的 Bash 中执行。数据继续放在当前仓库，脚本不会清空 data 或 runs。若 git status 显示未提交的代码修改，先保留修改再合并。若当前分支并非 main，先切回 main。不要执行 git clean。

```bash
conda activate rct-test
cd /mnt/data2/zhiyu/rct-test/rct-test
git status -sb
git pull --ff-only origin main
git log -1 --oneline
ls -lh data/TouchEx/data/*.parquet
```

确认四个 train 分片、一个 validation_unseen_matched、一个 test_unseen_matched 和一个 test_unseen_related。数据入口为 data/TouchEx，下面才是 data 子目录。保留其他下载文件即可。

## 2. 安装和自检

建议 Python 3.10–3.12。已装满足要求的 PyTorch 就沿用。无需 torchvision。CPU 可以跑完整套实验。若要用 A40，先确认当前环境的 PyTorch 能识别 CUDA。

```bash
python -V
python -m pip install -r requirements.txt
python -c "import torch,pyarrow; print(torch.__version__,pyarrow.__version__,torch.cuda.is_available())"
bash run.sh smoke
```

预期显示两个测试通过及 OK。测试会临时生成跨分片、乱序、带字符串编号的 Parquet，检查缺帧、重复帧、组别、交换一致性和语言输出，不动真实数据。

## 3. 准备真实数据

```bash
bash run.sh prepare data/TouchEx
ls -lh runs/features.npz
```

应依次看到 1008、60、54、48 次交互。默认从每次 120 帧等间隔取 16 帧，缓存约 47 MiB。可通过 --frames 32 --cache runs/f32.npz 做采样消融，训练时传同一个 --cache。数据、采样数或特征代码变化后要重新 prepare。train 不重新扫描原始文件。

## 4. 训练与自动评测

快速试跑可选，输出与正式结果分离。

```bash
bash run.sh train --epochs 2 --seeds 42 --out "runs/quick-$(date +%s)"
```

正式实验选择下面一种。默认轮数为每模型 30，随机种子为 42、1024、2026。每次使用新输出目录，已存在时拒绝覆盖。GPU 示例只使用物理卡 0，可按调度情况替换。默认自动选 CUDA 或 CPU。

```bash
OUT="runs/touch-$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES=0 bash run.sh train --device cuda --out "$OUT"
cat "$OUT/report.md"
```

在 CPU 上复现仓库参考结果可执行以下命令。

```bash
OUT="runs/cpu-$(date +%s)"
bash run.sh train --device cpu --out "$OUT"
cat "$OUT/report.md"
```

从预处理到评测也可以只执行一行，替代步骤 3 和 4。

```bash
bash run.sh all data/TouchEx
```

需要断开 SSH 时可在 tmux 中运行，或使用以下命令。进度以每个种子选中的轮次为单位，最后检查 language.csv 已写完且进程正常退出。

```bash
mkdir -p runs
OUT="runs/bg-$(date +%s)"
nohup bash run.sh train --out "$OUT" > "$OUT.log" 2>&1 &
echo "$! $OUT"
tail -f "$OUT.log"
```

## 5. 读结果

| 文件 | 内容 |
|---|---|
| config.json / manifest.csv | 运行参数、交互索引、划分与图像序列 SHA-256 |
| response.csv | 固定动作与力度档位，比较同物体同区域重复距离及跨物体距离 |
| report.md / summary.csv | 关键结果与全部均值、种子样本标准差、配对差值 |
| metrics.csv | 每种子各划分的指标与分母 n |
| pairs_*.csv | 跨物体有向配对真值和 E4、E5 预测，a、b 对应 manifest 的 index |
| sensitivity_*.csv | 每个物体对及每次排除一个物体后的 E5−E4 |
| questions_*.jsonl / language.csv | 问句、标准答案、按意图生成的预测与文本路由对照 |
| model_*.pt | E1–E3 和 E5 的最佳权重、归一化参数与选中轮次。E4 复用 E3 |

例如提取两个测试集的关键指标。先将 OUT 设为本次实际输出目录。

```bash
python - "$OUT" <<'PY'
import sys,csv,pathlib
d=pathlib.Path(sys.argv[1])
for r in csv.DictReader((d/'summary.csv').open()):
    if r['split'].startswith('test_') and r['condition']=='ordered' and r['metric'] in {
        'motion_f1','force_f1','cross_f1','gain_over_E4_cross_f1','C_acc','order_gain_motion_f1'
    }:
        print(r['split'],r['model'],r['metric'],r['mean'],r['std'])
PY
```

## 6. 故障定位

- 缺分片或 Parquet footer 报错时检查下载是否完整，按报错文件名补齐即可。无需重新下载全库。
- CUDA 不可用时用 --device cpu。设备、PyTorch 或图像解码版本变化可能使得数值略有变化。
- 输出目录已存在时换一个 --out，缓存可以继续用。单个种子没有样本标准差，表中留空。
- 出现帧数、标签或哈希冲突时先核实数据版本，不能直接跳过有问题的交互。
- 仓库仅提交程序及汇总数据。数据源为 Gemma McLean 和 Zhou Daniel Hao 的 [Touch-Ex](https://huggingface.co/datasets/gemixin/touch-ex)，请遵守数据卡署名和引用要求。
