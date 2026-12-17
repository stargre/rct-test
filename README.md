# RCT 跨材料触觉关系与中文对齐实验

**研究问题**　给定两段陌生材料的按压记录，改变查询深度，能否正确识别两者力响应的顺序变化？对齐物理关系句，是否比单独估计曲线、只训练比较器或追加无语义标签更好？

这是 RCT 上的**离线科学验证代码**。包括原始数据适配、校验、材料隔离、统计、训练、中文候选句检索、消融、配对置信区间、冻结基模选择题和报告。研究范围、基线与判据见 [实验协议](PROTOCOL.md)。环境、命令和结果解释按下列顺序操作。

> **当前证据范围**　实现时 Figshare 完整包返回 403。作者网页公开的材料 0701420 已通过 288 张真实图像解码和测力曲线检查。30 种合成材料用于训练及评测程序联调。没有用它们代替真实跨材料结果。完整包的日志列格式尚待实包核验，默认优先与作者网页的 288 个力值逐行比对，无法核验时会停止。历史测试见 [验证记录](VALIDATION.md)。

## 1．准备环境

建议 Ubuntu 22.04/24.04、Python 3.12。Windows 建议 WSL2，或通过 SSH 在 Linux 服务器执行。无需安装 ROS、Isaac Sim 或官方 TVL 整套环境。命令均从仓库根目录运行。已有 Python 3.12 时也可使用 venv 替代 Conda。

~~~bash
git clone https://github.com/stargre/rct-test.git
cd rct-test
conda create -n rct-test python=3.12 -y
conda activate rct-test
python -m pip install -U pip
~~~

两种 PyTorch 安装方式**只选一种**。A40 或 RTX 4090 服务器上先运行 nvidia-smi。驱动支持 CUDA 12.8 时可用以下命令。其他驱动组合参考 [PyTorch 2.8.0 官方安装表](https://pytorch.org/get-started/previous-versions/)。

~~~bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
~~~

没有 GPU 或只想先运行数据检查，改用以下命令。

~~~bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
~~~

继续安装。基础版本离线训练，不需要 Hugging Face 权重或 API 密钥。

~~~bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m rct --help
~~~

CPU 版输出 False 正常。GPU 版若为 False，不要加 --device cuda，先排查当前 Conda、驱动和 PyTorch 版本。下次连接服务器先进入仓库，再 conda activate rct-test。

## 2．先用合成材料跑通整个程序

~~~bash
bash run.sh smoke
~~~

通过标志为单元测试出现 OK，随后显示 60 条序列、训练/验证/测试 20/5/5 种合成材料，最后打印 Done 和报告路径。打开 runs/smoke-时间/report.md。每次新建一个目录。合成图像按已知函数生成，不能解释其准确率为真实科研结果。

## 3．复核作者发布的真实单材料样例

~~~bash
bash run.sh web
cat runs/web/audit.json
~~~

结果应包含 1 种材料、18 条序列、288 帧。检查 runs/web/curves.png 和 sequences.csv。网页样例只能验收图像读取、顺序和力值。程序会拒绝将单一材料划成训练/测试。若下载 288 张图较慢，只需要用于比对的真实力值时可执行下面这一条，跳过上面的 web 步骤。

~~~bash
python -m rct.sample web data/web --force-only
~~~

## 4．获取完整 RCT，生成统一索引

1. 打开 [作者项目主页](https://faerber-lab.github.io/RCT/#download) 或 [Figshare 官方入口](https://figshare.com/s/a5ed417ba6602ccad0f6)，按页面说明取得完整数据。官方代码仓库和本仓库都不包含完整数据。若链接失效，请以 [作者 README](https://github.com/faerber-lab/RCT) 的新地址为准。
2. 解压到本仓库的 data/RCT/，允许再套一层目录。保留 material_*/tactile_data 与同一材料下的 force_data 相对结构。若服务器无法访问下载页，可在已获数据的电脑上将解压目录复制到服务器。若是标准单文件 ZIP，可用下列示例，将路径替换为实际路径。

~~~bash
mkdir -p data/RCT
unzip "/path/to/downloaded.zip" -d data/RCT
bash run.sh prepare data/RCT
cat runs/audit/audit.json
~~~

prepare 会先打印目录数、例图、测力日志样例及从 0 开始的数字列编号。不存在 frames.csv 时，自动寻找与作者公开样例对应的机器人高度和 Fz 列，按高度匹配图像，复核后写出 data/RCT/frames.csv，再逐张解码。若已有 frames.csv，直接按下面的标准格式读入，不自动改写。若你把数据放在其他位置，把下文每个 data/RCT 换为实际根目录。

**正式运行前检查**　预期规模约 122 种材料、3 个传感器、1,832 条接触序列、29,279 帧，取决于发布版本。原始力日志若有负号，适配器按作者展示的 |Fz| 取绝对值。文件名 depth_108.5.png 给出的通常是机器人 z 高度，越小越深。程序以最高 z 为该次首帧零点，换算成相对推进量。检查 sequences.csv 的首末值、步长和 curves.png。异常时先核实标定、单位、起点及信号列，不能因为某条曲线不单调就删除。

### 索引异常时怎么做

~~~bash
python -m rct inspect data/RCT
~~~

- 目录为 0 时检查是否解压、是否只下载了论文代码或网页样例。默认适配的图片格式为 material_ID/tactile_data/position_P/sensor_S/contact_frames/depth_Z.png，对应 material_ID/force_data/position_P_sensor_S.txt。
- 解析器要求一行一个测量点，数值列数一致，含可与图片高度一对一匹配的 z 列。若多个候选列，查看 inspect 输出。**仅当实际日志确认第 0 列是 z、第 3 列是 Fz 时**可以执行下述示例，不得盲填。若没有网页样例且已独立核验日志，可以省略 --reference，但要记录手工核对过程。

~~~bash
python -m rct index data/RCT --z-col 0 --fz-col 3 --reference data/web/frames.csv
python -m rct audit data/RCT --images --out runs/audit-manual
~~~

- 若已存在索引，请用 --csv 指定新索引路径，后续 audit、analyze 和 run 必须传相同的 --csv。脚本不会覆盖旧索引。
- 若版本不同，如只有单独元数据表、时间戳日志、多个采样点对应一帧，不要按行号强拼。将作者给出的映射按以下列导出为 UTF-8 CSV。image 是解压根目录下的相对路径，逐帧唯一。用 --csv 直接传给 audit、analyze、run 和 suite 即可跳过 index。保留前导零，统一标识。同一材料、传感器、位置仅含一次按压。如有重复，将同步重复编号附在 position 后，跨材料保持相同约定。下列仅为格式示意。

~~~csv
material,sensor,position,depth_mm,force_n,image
0701420,1,1,0.0,17.36,material_0701420/tactile_data/position_1/sensor_1/contact_frames/depth_108.5.png
0701420,1,1,0.1,17.04,material_0701420/tactile_data/position_1/sensor_1/contact_frames/depth_108.4.png
~~~

必须有真实测量的法向力及对应帧。无力值、只有材质文本标签的版本不能用于本研究。不能把未知单位或未校准的电压直接标为 N。

## 5．先看物理假设，暂时不训练

~~~bash
python -m rct analyze data/RCT --out runs/physics --split-seed 42
cat runs/physics/sensitivity.csv
cat runs/physics/offset_sensitivity.csv
cat runs/physics/support.csv
~~~

- 看训练分区的 directional 和 flips，前者是浅深两点都超过容差的比较次数，后者是其中顺序翻转的次数。near 指落在预设容差内，不足以证明物理等效。
- 看 offset_sensitivity.csv。若首帧、前三帧中位数与原始力读数三种口径得出不同结论，优先检查起点和传感器偏置。默认的 0.25 N、0.5 N/mm 只是探索阈值，未按 RCT 仪器噪声校准。可用 --eps-f 和 --eps-k 修改，在看测试结果前锁定。
- 检查 split.csv，确认两个测试对象均未在训练中出现。小于 12 种有效材料会拒绝训练。只使用从 0 到 1.2 mm、每 0.1 mm 均有观测的轨迹。若有效数锐减，先查缺帧、网格和零点，不能靠外推补齐。
- analyze 会输出所有分区用于复核，正式研究只用训练分区制定规则。若已按测试数据调整问题，需要重新留出未使用的材料。

## 6．从单次训练到正式对照

先用单个传感器、每位置限制 300 个训练对进行试跑。--cap 只对训练采样，测试使用全部符合条件的物体对。GPU 可用时自动选择 CUDA。

~~~bash
python -m rct run data/RCT --sensor 1 --cap 300 --epochs 3 --bootstrap 100 --out runs/pilot
cat runs/pilot/report.md
~~~

完整基础版本使用所有传感器，在相同传感器和位置编号内配对。训练 20 轮上限，验证集连续 5 轮没有提升就停止。每次都需要新的 --out 路径。

~~~bash
python -m rct run data/RCT --out runs/full --epochs 20 --bootstrap 1000 --split-seed 42 --seed 42
cat runs/full/report.md
cat runs/full/language.csv
cat runs/full/paired_bootstrap.json
~~~

正式多划分实验可用下述命令。默认运行两种力定义、三次材料划分，每次一个训练种子。若要每个划分再做三次初始化，可加 --seeds 42,1024,2026。它会按材料划分内先平均训练种子，再跨划分汇总。

~~~bash
python -m rct.suite data/RCT --out runs/suite --splits 42,1024,2026 --modes increment,raw --epochs 20 --bootstrap 1000
~~~

查看 runs/suite/summary.csv 和 all.csv。单次训练结果在 increment_split42_train42 等目录。不要挑最好的种子作为主结论。

## 7．使用冻结视觉与中文预训练模型

基础版使用 8×8 RGB 网格、相对首帧变化和中文字符 n-gram。用于验证流程、检查物理标签及做低成本基线。正式研究建议增加冻结 DINOv2 和多语言句编码器。下例需要能访问模型仓库，或将模型 ID 替换为已下载的本地目录。

~~~bash
python -m pip install -r requirements-extra.txt
python -m rct run data/RCT --out runs/pretrained --dino facebook/dinov2-small --text-encoder sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --epochs 20 --bootstrap 1000
~~~

用同样的 --dino 和 --text-encoder 参数也可运行 rct.suite。不同划分会重复提特征，先跑一组估计成本。未把 AnyTouch 2 权重作为必需依赖。默认是四种预定义查询和候选陈述的匹配，不能当成开放式问答成绩。

## 8．可选的冻结基模决策实验

准备一个本地、支持 Hugging Face chat template 的因果语言模型，权重须能放进单卡或 CPU 内存。用其本地目录替换下列占位路径。先用 50 题确认输出能解析，再完整运行。所有处理都在本地，不访问模型 API。

~~~bash
python -m rct.decision runs/full /path/to/local-chat-model --limit 50 --out runs/chat-check
python -m rct.decision runs/full /path/to/local-chat-model --out runs/chat-full
~~~

每题需选出在 1.2 mm 的力响应更小、同时在 0.8～1.2 mm 平均力增长率更大的对象，允许无解。分别给无信息、曲线基线、关系符号、等价自然语言、文本分支和真实关系。检查 scores.json 中 invalid 比例和 answers.csv 的类别分布。程序只接受 A/B/N，无效输出按错答。任务只有有限种关系组合，程序缓存重复提示，同一组合大量复现不能视作独立语言题。换第二个冻结模型复核。

## 9．先看哪几个文件

| 文件 | 回答的问题 |
|---|---|
| report.md、metrics.csv | 主模型和各对照的宏 F1、双深度全对率、误翻率、差值 MAE |
| split.csv、support.csv、pairs.csv | 材料分区、类别数量和每个物体对的真实差值 |
| sensitivity.csv、offset_sensitivity.csv | 反转对容差、力基线的敏感性 |
| predictions.csv、statements.csv | 每条预测、未见模板的真实和预测陈述 |
| language.csv、checks.json | 三选一、12 候选检索、措辞和顺序交换一致性 |
| paired_bootstrap.json | 同一批测试材料上的配对差值及探索性 95% 区间 |
| decisions.csv、selection.json | 确定性规则选择，和单独的冻结基模实验分开 |
| config.json、prompts.json、模型 .pt、normalization.npz | 参数、索引校验值、版本、模板、最佳权重和训练分区归一化参数 |

研究判断以 [实验协议](PROTOCOL.md) 为准。可用 python -m rct run --help 查看开关。记录 git rev-parse HEAD、python -m pip freeze、原始存档校验值、预训练权重版本与任何手工对齐步骤，便于复现。

数据来源：[He, Färber & Calandra, RCT](https://arxiv.org/abs/2606.31694) · [项目和数据许可](https://faerber-lab.github.io/RCT/) · [作者源码](https://github.com/faerber-lab/RCT)。请按原作者许可署名。本仓库不分发数据、访问凭据或模型权重。
