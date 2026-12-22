# 残差 LSTM 语音情感识别的复现与改进

课程论文由 Daniil Krasnoproshin 和 Maxim Vashkevich 发表于 IEEE DSPA 2026，题为 *Speech Emotion Recognition Using Attention-Based LSTM-Network With Residual Connection*。论文表 I 报告 ResLSTM-SA-h64 的十次 UAR 均值为 **62.32%**，最高为 **65.17%**。 [IEEE 出版记录](https://doi.org/10.1109/DSPA69176.2026.11476771) · [开放全文](https://arxiv.org/html/2606.03359v1) · [作者源码](https://github.com/Mak-Sim/ResLSTM-SER)

本项目使用完整的 RAVDESS 纯语音子集。每折的训练、验证和测试演员互斥，五折正好覆盖 1,440 条样本。UAR 是八类召回率的算术平均值。每组实验先合并五折折外预测，再计算 UAR、准确率和宏平均 F1。 [数据发布页](https://zenodo.org/records/1188976)

## 实测结果

| 方法 | UAR | 说明 |
| --- | ---: | --- |
| 论文 ResLSTM-SA-h64 | 62.32% | 十次均值，单次最高 65.17% |
| 本地 ResLSTM 基线 | 38.35% | 按公开结构、声学特征和演员划分重训 |
| 验证集重新选参基线 | 39.41% ± 2.40 个百分点 | 三次 UAR 为 42.19%、36.33%、39.71% |
| 同训练设置的掩码 ResLSTM | 38.45% | 三次运行均值，每折 45 轮、批大小 64、学习率 0.0006 |
| ResLSTM 加手工韵律特征 | 46.22% | 句级韵律和声学统计加掩码注意力 |
| ResLSTM 加语音活动和动态特征 | 49.70% | 仅使用 RAVDESS，三次运行均值 |
| 声学 SVM 加韵律 | 58.40% | 比 MFCC 与色度 SVM 高 9.05 个百分点 |
| 源码区间选参 ResLSTM 基线 | **52.15% ± 1.50 个百分点** | 46,772 参数无泄漏重训，三次为 52.60%、53.71%、50.13%（+12.74 个百分点） |
| 初始三层拼接 ResLSTM + WavLM | 70.07% ± 0.91 个百分点 | 三次 UAR 为 69.47%、71.35%、69.40%，均高于论文最高值 |
| 三层冻结 WavLM 加 MLP | 71.94% ± 0.33 个百分点 | 与初始双分支同一训练设置和种子，74,264 个可训练参数 |
| 验证集选权的后期融合 | 72.14% ± 1.43 个百分点 | 逐折验证选权，融合三层单支路和初始双支路的预测概率 |
| 六层自适应 WavLM 单支路对照 | 73.09% ± 0.45 个百分点 | 第 2/4/6/8/10/12 层可学习池化加解耦投影，74,798 个可训练参数 |
| 冻结 WavLM 加 SVM | 74.54% | 固定特征多核对照 |
| **零初始化门控残差双分支融合** | **74.80% ± 0.66 个百分点** | 三次为 74.15%、74.54%、75.72%，相对六层单支路 +1.71 个百分点，演员配对 95% 条件区间 [+0.59, +2.78] |
| SVM 与三层 MLP 验证选权后融合 | 75.26% ± 0.41 个百分点 | 共用同一套 SVM，分别搭配三个三层 MLP 种子 |
| **门控残差双分支 + SVM 验证选权融合** | **75.30% ± 0.81 个百分点** | 三次为 74.22%、76.17%、75.52%，相对固定 SVM 的演员配对区间跨过零 |

本地折内重新选参的纯声学基线为 **52.15%**，与论文十次均值仍相差 **10.17 个百分点**。学习率单因素对照在相同批大小、Dropout、种子、演员划分和轮数下，得到 **38.87% → 52.15%**，演员配对 95% 条件区间为 **[+10.07, +16.36]** 个百分点。由于论文历史最优配置和逐次预测未公开，剩余差距无法定量归因。 [学习率审计](runs/baseline_lr_matched/audit.json) · [门控优化审计](report_assets/rigor/optimization_audit.json)

将已锁定的折内验证配置交给作者公开 Notebook 的训练循环，单次五折 UAR 为 **51.56%**。该次实验沿用 Notebook 的全语料归一化、打包序列和 CUDA 混合精度作为复现诊断。 [逐折指标](runs/author_notebook_replay/metrics.json) · [训练日志](runs/author_notebook_replay/training_stdout.txt)

使用 169,282 个可训练参数和 94,381,168 个冻结编码器参数的门控残差网络，比论文表 I 的 h64 最高值高 **9.63 个百分点**。同一批检查点把声学残差置零后，平均 UAR 为 **74.31%**。逐条门控比残差置零高 **0.50** 个百分点，比固定均值门控高 **0.17** 个百分点，两项演员配对条件区间均跨过零。整套双分支训练方案的收益与单次推理中残差的边际作用由不同的对照测量。 [门控推理审计](results/gate_inference_audit/audit.json)

## 文件

| 文件或目录 | 内容 |
| --- | --- |
| `prepare.py` | 从纯语音 ZIP 提取论文使用的 46 维帧序列和 235 维句级韵律及声学描述符 |
| `train.py` | 原论文 ResLSTM-SA-h64 的本地重建、掩码注意力、冻结 WavLM 单支路和特征融合分类 |
| `reproduce_baseline.py` | 用每折专属验证演员比较六种论文文本范围内的配置，再完整重训基线 |
| `reproduce_notebook_baseline.py` | 在作者公开 Notebook 学习率空间内执行严格折内无泄漏选参与三种子 100 轮重训 |
| `train_gated_fusion.py` | 六层自适应 WavLM 单支路对照、零初始化门控残差双分支融合及验证选权 SVM 后融合 |
| `verify_new_experiments.py` | 对全部 45 个新增检查点执行独立 CPU 前向重放、折内统计核验与演员配对自助法审计 |
| `diagnose_baseline_lr.py` | 学习率单因素对照及同机 CUDA 重跑核验 |
| `replay_author_notebook.py` | 从存档逐单元运行作者公开 Notebook 的标准化和五折训练 |
| `audit_gate_inference.py` | 固定门控检查点的声学残差与逐条门控干预 |
| `train_local.py` | 只用 RAVDESS 的活动掩码、倒谱差分、韵律和说话人对抗实验 |
| `prosody_ablation.py` | 韵律特征消融、传统模型和验证集选择的概率融合 |
| `ssl_features.py` | 使用冻结的 TorchAudio WavLM Base+ 提取语音表示 |
| `prepare_joint.py` | 将第 6、8、10 层的池化 WavLM 表示接入 ResLSTM 输入缓存 |
| `ssl_classify.py` | 在同一五折上评估冻结表示和 SVM 分类器 |
| `analyze.py` | 核对逐条预测并重算指标、混淆矩阵与配对区间 |
| `verify_experiments.py` | 独立复核数据、配置、检查点、预测概率和训练重跑 |
| `runs/` | 神经网络的配置、验证日志、检查点和逐条折外预测 |
| `results/` | SVM 等对照方法的训练记录、模型和折外预测 |
| `paper_source/` | 作者公开仓库的下载副本及其 MIT 许可证 |
| `report_assets/matlab/` | MATLAB 绘图脚本、FIG、矢量 PDF 和文档嵌入的 PNG |
| `report_assets/visio/` | 原生 Visio VSDX 与 Word 插图 |
| `report_assets/rigor/` | 新增 CUDA 控制实验的运行脚本与检查点审计 |

## 在这台电脑复跑

以下命令在项目根目录的 PowerShell 执行。当前机器已有两个环境。特征提取用 Python 和 librosa 0.11.0，训练用 PyTorch 和 TorchAudio 2.9.1+cu130。已保存特征缓存，通常可以从第二组命令开始。

```powershell
$audioPy = 'D:\anaconda\envs\iccv_arl\python.exe'
$trainPy = 'D:\anaconda\envs\timegan\python.exe'
& $audioPy -B -u prepare.py Audio_Speech_Actors_01-24.zip --output features.npz --workers 4
& $trainPy -B -u ssl_features.py Audio_Speech_Actors_01-24.zip --reference features.npz --weights wavlm_base_plus.pth --output ssl_features.npz --device cuda --batch-size 8
& $trainPy -B -u prepare_joint.py --output joint_features.npz
```

```powershell
& $trainPy -B -u train.py --model baseline --runs verification/runs --seeds 42 --epochs 100 --device cuda --amp
& $trainPy -B -u reproduce_baseline.py --output verification/runs/baseline_reproduction --screen-epochs 30 --epochs 100 --seeds 42
& $trainPy -B -u reproduce_baseline.py --selection verification/runs/baseline_reproduction/validation_selection.json --output verification/runs/baseline_reproduction_confirmed --screen-epochs 30 --epochs 100 --seeds 142 242
& $trainPy -B -u train.py --model improved --runs verification/runs --seeds 42 --epochs 100 --device cuda --amp
& $trainPy -B -u train_local.py --device cuda --amp --preset regularized --output verification/runs/local_reslstm --epochs 80 --batch-size 64 --seeds 42 142 242
& $trainPy -B -u train.py --model masked --name matched_budget --runs verification/runs --seeds 42 142 242 --epochs 45 --batch-size 64 --lr 0.0006 --device cuda --amp
& $trainPy -B -u train.py --features joint_features.npz --model improved --name reslstm_wavlm --runs verification/runs --seeds 42 142 242 --epochs 45 --batch-size 64 --lr 0.0006 --prosody-width 48 --device cuda --amp
& $trainPy -B -u train.py --features joint_features.npz --model wavlm_only --name wavlm_only_control --runs verification/runs --seeds 42 142 242 --epochs 45 --batch-size 64 --lr 0.0006 --prosody-width 48 --device cuda --amp
& $trainPy -B -u prosody_ablation.py --output verification/prosody --threads 2
& $trainPy -B -u ssl_classify.py --output verification/ssl --threads 2
foreach ($seed in 42, 142, 242) {
    & $trainPy -B -u prosody_ablation.py --classic-predictions "verification/runs/wavlm_only_control/seed_$seed/predictions.npz" --neural-predictions "verification/runs/reslstm_wavlm/seed_$seed/predictions.npz" --output "verification/wavlm_control_fusion/seed_$seed"
}
```

各折使用训练样本估计标准化参数。网络检查点、SVM 超参数及融合权重根据当折验证演员的 UAR 选取。复现基线保留 46,772 个可训练参数和作者 Notebook 的前向结构。原仓库缺少记录最佳超参数的 Optuna 数据库，作者的 h64 记录公布了权重衰减 0.0016。初次复现采用该值，后续在验证演员上比较论文取值范围内的六组配置。 [作者训练代码](https://github.com/Mak-Sim/ResLSTM-SER/blob/f2b74391a70f5ae2be80064bd37634429c07d9fa/train.ipynb)

按初次基线的超参数，使用作者 Notebook 的打包序列和全语料归一化进行诊断，单次五折 UAR 为 40.82%。全语料统计量包含测试录音。该诊断留在 `runs/baseline_notebook_diagnostic/`。

## 实验复核

全部 1,440 段录音的两种特征从 WAV 重新提取后与缓存逐项一致。三个种子的 15 个折模型在 CUDA 上重新训练，4,320 条测试预测和 1,800 条验证预测的概率全部一致。CPU 独立重放有两条测试预测在极接近的前两类之间互换，具体样本和概率已保存。 [复核说明](analysis/audit/审计说明.md) · [审计数据](analysis/audit/audit.json)

```powershell
& $trainPy -B -u verify_experiments.py --output verification/audit --threads 2 --repeat-run runs/reslstm_wavlm_retrained --recomputed-wavlm .work/wavlm_recomputed.npz --baseline-runs runs/baseline_reproduction runs/baseline_reproduction_confirmed
```

已有结果可从折外预测重算，以下命令将汇总写到 `verification/analysis`。

```powershell
& $trainPy -B analyze.py 'Tuned ResLSTM baseline=runs/baseline_reproduction,runs/baseline_reproduction_confirmed' 'Local ResLSTM=runs/baseline' 'Matched ResLSTM=runs/matched_budget,runs/matched_budget_confirmed' 'ResLSTM + prosody=runs/improved' 'Local robust ResLSTM=runs/local_reslstm' 'Frozen WavLM + SVM=results/ssl/wavlm_svm_predictions.npz' 'ResLSTM + WavLM=runs/reslstm_wavlm,runs/reslstm_wavlm_confirmed' --out verification/analysis
```

新增消融可以从保存的逐条预测重算，并核对后期融合权重是否逐折取自验证集。MATLAB 脚本从同一批保存结果绘制三张实验图。

```powershell
& $trainPy -B .work/template_report/verify_ablation.py
& $trainPy -B report_assets/matlab/derive_control_plot_data.py
& 'D:\matlab\bin\matlab.exe' -batch "addpath('report_assets/matlab'); make_report_figures"
```

完整版的概率校准和覆盖率分析使用四种方法的原始折外概率，保持三个训练种子和文件名对齐。各分箱和覆盖率采样数据可由以下命令重算。

```powershell
& $trainPy -B report_assets/matlab/derive_probability_diagnostics.py
& 'D:\matlab\bin\matlab.exe' -batch "addpath('report_assets/matlab'); make_probability_figures"
```

## 修订版组件对照

四个设置分别检验补零掩码、近等参数的分类头和第 8 层表示。每个设置训练三个种子的五折模型，共 60 个 CUDA 对照检查点。与固定第 8 层相比，三层聚合在单支路与双分支中的 UAR 差值分别为 +2.04、+2.82 个百分点。掩码、近等参数两种结构和单支路宽度的配对区间包含零。全部区间以固定模型与演员划分为条件。 [复跑与审计结果](report_assets/rigor/controls_audit.json) · [原生 Visio 流程图](report_assets/visio/说话人独立实验流程_Visio.vsdx)

```powershell
& .\report_assets\rigor\run_controls.ps1 -TrainPython $trainPy -RunFolder verification/rigor_controls -LayerCache verification/rigor_controls/joint_layer8.npz
& $trainPy -B report_assets/rigor/verify_controls.py --run-folder verification/rigor_controls --layer-cache verification/rigor_controls/joint_layer8.npz --output verification/rigor_controls/controls_audit.json
& 'D:/matlab/bin/matlab.exe' -batch "addpath('report_assets/matlab'); make_matched_controls_figure"
```

MATLAB 默认读取项目归档的 `report_assets/rigor/controls_audit.json`。复跑验证汇总独立写在 `verification/rigor_controls`。

## 图文增强版绘图

补充的十张实验图由 MATLAB R2024b 绘制。MATLAB 目录为每张图保存了 PNG、可编辑 FIG 及 PDF。数据来源对应到原始 WAV、特征缓存、训练日志、验证概率、折外预测与检查点审计。

```powershell
& $audioPy -B report_assets/matlab/method_visuals/prepare_method_data.py
& $trainPy -B report_assets/matlab/derive_evidence_figure_data.py
& $trainPy -B report_assets/matlab/derive_training_and_fusion_diagnostics.py
& $trainPy -B report_assets/matlab/derive_audit_and_budget_plot_data.py
& 'D:/matlab/bin/matlab.exe' -batch "addpath('report_assets/matlab', 'report_assets/matlab/method_visuals'); make_method_figures; make_evidence_figures; make_training_and_fusion_figures; make_audit_and_budget_figures"
```

## 补充的验证选权融合

固定 SVM 分别与三个种子的 WavLM 单支路 MLP 作后期融合。每折权重只按两名验证演员的 UAR 选出。三个结果的平均 UAR 为 75.26%，比固定 SVM 高 0.72 个百分点。固定模型与演员划分条件下的配对 95% 区间为 [−0.80，2.71] 个百分点。 [逐折权重与核验](results/svm_mlp_validation_fusion/audit.json)

```powershell
& .\report_assets\rigor\run_svm_mlp_fusion.ps1 -TrainPython $trainPy -RunFolder verification/svm_mlp_fusion
```

## 源码区间基线重训与门控残差双分支优化

以下命令复现源码学习率空间的无泄漏基线（`runs/baseline_notebook_lr`）、六层自适应 WavLM 单支路对照（`runs/wavlm_6layer_control`）、零初始化门控残差双分支网络（`runs/gated_reslstm_wavlm`）、SVM 验证选权后融合（`results/gated_svm_fusion`）、45 个检查点的 CPU 独立重放审计以及更新后的全部 MATLAB 图表与终稿报告：

```powershell
& $trainPy -B -u reproduce_notebook_baseline.py --output runs/baseline_notebook_lr --screen-epochs 45 --epochs 100 --seeds 42 142 242
& $trainPy -B -u train_gated_fusion.py --seeds 42 142 242 --epochs 50 --batch-size 64
& $trainPy -B -u verify_new_experiments.py
& $trainPy -B report_assets/matlab/derive_additional_figure_data.py
& 'D:/matlab/bin/matlab.exe' -batch "addpath('report_assets/matlab'); make_report_figures; make_additional_figures"
```

## 实验核查版复跑

[课程报告实验核查版](智能语音期末报告_实验核查版.docx) · [原生 Visio 流程图](report_assets/visio/门控双分支实验流程_Visio.vsdx)

学习率对照和 Notebook 直接运行使用 RTX 4060 Laptop GPU。前者为稠密序列单精度，后者按公开代码使用打包序列和自动混合精度。门控推理干预在 CPU 重放已经训练好的 15 个 CUDA 检查点。以下复跑输出写入独立目录。

```powershell
& $trainPy -B -u diagnose_baseline_lr.py --output verification/baseline_lr_matched
& $trainPy -m pip install --no-deps --target .work/notebook_dependencies pytorch-ignite==0.5.2
& $trainPy -B -u replay_author_notebook.py --output verification/author_notebook_replay
& $trainPy -B verify_author_notebook.py --run verification/author_notebook_replay
& $trainPy -B -u audit_gate_inference.py --output verification/gate_inference_audit
```

MATLAB 读取报告对应的原始归档结果。Word 先根据实测页面生成目录页码，再核对更新后的引用与页码。

```powershell
& ./.work/build_speaker_flow_visio.ps1 -Gated
& 'D:/matlab/bin/matlab.exe' -batch "addpath('report_assets/matlab'); make_reproduction_audit_figures"
& .\.work\template_report\render_extended.ps1 -Checked
& .\.work\template_report\render_extended.ps1 -Checked -Verify
& $trainPy -B .work/template_report/publish_dense.py --checked --output 智能语音期末报告_实验核查版.docx
```

## 基线差距复核

[基线差距复核版报告](智能语音期末报告_基线差距复核版.docx)

使用同一套 Notebook CUDA 流程，公开 Notebook 模型、仓库单头模块、同初始化折叠投影模块的 UAR 分别为 **51.56%、56.38%、52.34%**。保留可学习投影相对折叠投影提高 **4.04** 个百分点。八个候选直接按测试折选参的表观增益比逐折验证选参高 **1.43** 个百分点。仓库单头模块的实测仍距论文均值 **5.94** 个百分点。 [统一审计](runs/notebook_gap/audit.json)

对照用的配置先固定在 `runs/notebook_gap/config.json`。公开源码模块和 Notebook 的比较使用相同的五折、缓存特征、训练循环及逐折超参数。稠密训练器另外用于同初始权重的注意力投影对照，以及标准化范围和 CUDA 精度的 2×2 对照。八个候选均按各折验证 UAR 选择检查点。用测试折选超参数的分数仅用于诊断选参规则。 [公开模型模块](https://github.com/Mak-Sim/ResLSTM-SER/blob/f2b74391a70f5ae2be80064bd37634429c07d9fa/src/models/res_lstm.py)

在新目录训练和复核，用已归档的 51.56% 回放作为参照。

```powershell
& $trainPy -B -u replay_author_notebook.py --attention-source module --output verification/author_module
& $trainPy -B verify_author_notebook.py --run verification/author_module
& $trainPy -B -u replay_author_notebook.py --attention-source module-collapsed --output verification/author_module_collapsed
& $trainPy -B verify_author_notebook.py --run verification/author_module_collapsed --module-reference verification/author_module
& $trainPy -B -u diagnose_notebook_gap.py --output verification/notebook_gap
& $trainPy -B summarize_notebook_gap.py --controls verification/notebook_gap --module-run verification/author_module --collapsed-run verification/author_module_collapsed
```

用 `runs/notebook_gap/audit.json` 中的归档结果重建报告。

```powershell
& 'D:/matlab/bin/matlab.exe' -batch "addpath('report_assets/matlab'); make_notebook_gap_figure"
& .\.work\template_report\render_extended.ps1 -Gap
& .\.work\template_report\render_extended.ps1 -Gap -Verify
& $trainPy -B .work/template_report/publish_dense.py --gap
```

## 数据与权重

- RAVDESS 纯语音 ZIP 的 MD5 为 `bc696df654c87fed845eb13823edef8a`。 [发布页与许可证](https://zenodo.org/records/1188976)
- WavLM 权重的 SHA-256 为 `136a3e720c04f2c77bf7a4dc6a3868b14d5a2c145a988114b733cb1a8428be98`，编码器包含 94,381,168 个冻结参数。官方 Base+ 权重采用通用无标签语音预训练，本实验未对编码器做微调。 [TorchAudio 文档](https://docs.pytorch.org/audio/2.0.0/generated/torchaudio.pipelines.WAVLM_BASE_PLUS.html) · [权重文件](https://download.pytorch.org/torchaudio/models/wavlm_base_plus.pth)
