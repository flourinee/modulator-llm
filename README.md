# Modulator vs Llama+MatFormer — Bilingual Base LLM Training & Benchmark Suite

面向 **Google Colab G4（RTX PRO 6000 Blackwell, 96 GB）** 打造的中英双语 Base LLM 从零训练与公平消融对比工程：在同一份 6 源公开双语语料、完全对齐的参数预算（`100% / 50% / 25%` 误差 `< 0.1%`）与同一套 `lm-evaluation-harness` 公开评测榜单下，对比 **Modulator（Haar 小波-波场架构）** 与 **标准 Llama + MatFormer 对照组**。

## 核心特性

1. **Haar-Band 严格对齐预设**（$G = D/16$ 为 `band_dim` 整数倍）：
   - `bilingual-185m`：`d_full=1024, L=10, 16×64, vocab=49,152`（活跃参数 `187M / 59M / 21M`，默认快速双跑消融档）
   - `bilingual-380m`：`d_full=1024, L=24, 16×64, vocab=49,152`（活跃参数 `378M / 107M / 33M`，G4 主力甜点档）
   - `bilingual-755m`：`d_full=2048, L=12, 16×128, vocab=49,152`（活跃参数 `755M / 214M / 66M`，高配进阶档）
2. **融合加速与完整推理缓存**：
   - `modulator_llm/ops.py` 内置 **Triton 融合算子**（自适应 4/8/16 点 Haar SwiGLU、GatedBandRMSNorm、CausalWavefrontConv2d）与比特级 PyTorch 回退，无 `.cu` 架构编译兼容问题，原生兼容 Blackwell G4；
   - `DispersiveBandAttention` 优先使用 PyTorch `flex_attention` 融合色散偏置 $-\gamma_h(t-s)$；
   - 完整实现 **Attention KV Cache + 2D Conv 2 行状态缓存**，增量解码严格 $O(1)$。
3. **免申请 6 源中英双语公开训练集**（`scripts/prepare_data.py` 流式直写 `uint16` memmap）：
   - `25%` `openbmb/Ultra-FineWeb` (`split="zh"`)
   - `20%` `opencsg/chinese-fineweb-edu-v2`
   - `20%` `openbmb/Ultra-FineWeb` (`split="en"`)
   - `15%` `HuggingFaceFW/fineweb-edu` (`sample-10BT`)
   - `12%` `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`)
   - `8%`  `HuggingFaceTB/finemath` (`finemath-4plus`)
4. **公开榜单打擂系统**（`scripts/eval_benchmark.py` + `modulator_llm/lm_eval_wrapper.py`）：
   - 直接调用 `lm-evaluation-harness` 在 `r = 1.0 / 0.5 / 0.25` 评测 `hellaswag, piqa, winogrande, arc_easy, arc_challenge, lambada_openai, ceval-valid, cmmlu`，同时测 1×/2× 长度外推 PPL 与吞吐，输出 `benchmark_report.md`。

## 快速开始

### 1. 运行自动化不变性与冒烟测试
```bash
pytest -v tests/test_invariants.py
```

### 2. Google Colab 单卡训练
将本目录上传至 Google Drive 的 `MyDrive/modulator-llm`，在 Colab 选择 GPU 运行时，打开 [训练 Notebook](notebooks/colab_g4_bilingual_train.ipynb)。默认训练批量面向 G4，换卡时请先检查显存和原生 BF16 支持。压测与正式训练分别从 `smoke/` 和 `full/` 下的检查点续训。

可在第 3 节设置 `RUN_CONV_BENCHMARK = True`，或直接运行以下命令，无需语料或模型权重。

```bash
python scripts/bench_conv_backward.py --preset bilingual-185m --seq_len 1024 --repeats 16
```

基准在同一张卡上交替测量四种组合，分别切换参数梯度的原子累加与两阶段归约、输入梯度的 `16×32` 与 `4×32` 分块。默认训练使用两阶段归约和 `4×32`。输出包含预热后的反向耗时中位数、已分配显存峰值增量和五组梯度误差。显存不足时脚本会缩小测试批量，请按实际输出的形状比较各次结果。

### 3. 命令行手动运行示例
```bash
# 制备 49k 双语分词器与 4B tokens 流式分片
python scripts/prepare_data.py --out_dir ./data_4b --train_tokenizer --build_shards --target_tokens 4000000000

# 训练 Modulator (支持 --resume auto 断点续训)
python scripts/train.py --arch modulator --preset bilingual-185m --data_dir ./data_4b --out_dir ./runs/mod_185m

# 训练同参数 Llama + MatFormer 对照组
python scripts/train.py --arch llama_matformer --preset bilingual-185m --data_dir ./data_4b --out_dir ./runs/base_185m

# 公开榜单 + 2x 外推并排评测
python scripts/eval_benchmark.py \
    --modulator_ckpt ./runs/mod_185m/final.pt \
    --baseline_ckpt ./runs/base_185m/final.pt \
    --tokenizer ./data_4b/tokenizer_bilingual_49152.json \
    --data_dir ./data_4b \
    --out_dir ./runs/report_185m \
    --run_lm_eval
```
