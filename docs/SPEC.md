# 规范文档：数据契约、持久层表结构与接口协议

## 1. 核心数据契约

### 1.1 原始测点 (`PullerSample`)
| 字段 | 类型 | 物理含义与约束 |
| --- | --- | --- |
| `sample_id` | `str` | 炉次内唯一测点标识（用于规范化排序） |
| `ingot_id` | `str` | 锗晶锭编号，例如 `GE26-INGOT-01` |
| `furnace_zone` | `str` | 热屏温区：`shield_upper` / `shield_mid` / `melt_collar` / `crucible_rim` |
| `epoch_sec` | `float` | 采样时间戳（秒），归属窗口遵循左闭右开 `[window_start, window_end)` |
| `seed_rpm` | `float` | 籽晶旋转速度（rpm） |
| `crucible_temp_k` | `float` | 坩埚壁温（K），正常工况约 `1200–1260 K` |
| `pull_rate_mmh` | `float` | 提拉速率（mm/h） |
| `melt_gap_mm` | `float` | 热屏与熔体液面间隙（mm） |
| `oxygen_ppm` | `float` | 间隙氧浓度（ppm），有效值 `>= 0` |
| `carbon_ppm` | `float` | 替位炭浓度（ppm），有效值 `>= 0` |
| `sensor_flag` | `int` | `0` 为正常采样，非 `0` 为传感哨兵或探头失锁 |
| `is_padding` | `bool` | 是否为定长微批尾部填充槽位 |

### 1.2 规则版本 (`RuleVersionRecord`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `version_id` | `str` | 规则版本唯一标识，例如 `rv-1`、`rv-2` |
| `status` | `str` | `active` / `superseded` / `rolled_back` |
| `oxygen_scale_ref` | `float` | 氧浓度归一化参考均值 |
| `carbon_scale_ref` | `float` | 炭浓度归一化参考均值 |
| `temp_scale_ref` | `float` | 坩埚温度参考基准（K） |
| `decay_alpha` | `float` | 拉晶梯度步进衰减系数 `(0, 1]` |
| `grad_clip_limit` | `float` | 热场梯度裁剪上限 `> 0` |
| `drift_z_limit` | `float` | 跨批离群偏差门限 `> 0` |

### 1.3 晶锭检查点 (`IngotCheckpoint`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `ingot_id` | `str` | 晶锭编号（主键） |
| `rule_version` | `str` | 当前生效的规则版本 |
| `revision` | `int` | 乐观锁单调递增修订号 |
| `valid_samples` | `int` | 已计入的有效测点总数（不含填充/哨兵/撤回） |
| `oxygen_mean_ppm` | `float` | 精确对齐后的氧浓度均值 |
| `carbon_mean_ppm` | `float` | 精确对齐后的炭浓度均值 |
| `oxygen_sum_dec` | `str` | 精确十进制氧浓度累加字符串 |
| `carbon_sum_dec` | `str` | 精确十进制炭浓度累加字符串 |
| `thermal_grad_accum` | `float` | 裁剪并按衰减系数累积后的热场梯度值 |
| `digest_sha256` | `str` | 确定性归约状态摘要 |

## 2. SQLite WAL 表结构

持久化账本启用 `PRAGMA journal_mode=WAL` 与 `PRAGMA foreign_keys=ON`（测试支持 `:memory:`）：

1. `rule_versions`：存储所有规则版本及激活/回滚状态。
2. `ingot_checkpoints`：按 `ingot_id` 持久化最新对齐统计量、十进制累加器与乐观锁 `revision`。
3. `committed_batches`：按 `batch_id` 保证批次提交幂等性，保存归约摘要与撤回标记。
4. `quarantined_shards`：记录触发偏差门限而被降权隔离的离群炉片与原因码。
5. `retracted_batches`：记录迟到分片补偿撤回流水及扣减前后校验值。
6. `drift_gate_state`：按 `ingot_id` 持久化偏差门限的自适应锚点、当前同向连续计数（`streak`）与方向（`direction`），规则版本切换时开启全新门限纪元。
7. `batch_decisions`：按 `batch_id` 持久化每批的**原始偏差判定**（状态、原因码、z 值、权重、是否确认工艺偏移），同批重试只读取该表回放原判定，绝不重新评估。

### 2.1 偏差判定幂等与连续同向确认语义

- **同批重试**：`batch_decisions` 命中即原样返回首次判定（`idempotent_replay=true`），即使检查点锚点已移动也不会翻转结论；隔离记录与累计副作用严格只生效一次。
- **连续同向确认**：单片温和越限先降权（`downweighted`，权重 0.2）并累计同向 `streak`；当连续 `SHIFT_CONFIRM_STREAK=3` 个同向温和炉片出现时，判定为真实工艺偏移（`accepted` + `confirmed_process_shift`），自适应锚点平移到新工况，后续良晶全权接收。
- **坏炉片不被工艺偏移掩盖**：超过硬门限（`drift_z_limit * 1.35`）的严重离群片无论连续计数如何一律硬隔离（`quarantined`，权重 0），并把 `streak` 清零。
- **方向反转/恢复正常**：反向越限使 `streak` 重新计 1；门限内炉片将 `streak` 与 `direction` 清零，避免过早认可偏移。
- **极值兜底**：非有限/负值/哨兵读数在归一化层掩码；即便有限但量级超出 28 位十进制精度（如 `1e20 ppm`），`safe_quantize` 也会饱和到最大可表示值而非抛出 `InvalidOperation`，正常高基准微小方差精度不受影响。

## 3. HTTP 与 CLI 契约

### 3.1 CLI 子命令
- `python3 -m ge_czochralski.cli demo`：运行端到端直拉炉微批对齐演示，输出结构化 JSON 诊断报告。
- `python3 -m ge_czochralski.cli bench --items 1000 --batch-size 32`：测量吞吐（items/s）、P95 单批时延（ms）与 `tracemalloc` 峰值内存（KB）。追加 `--inject-extremes` 可在流中混入 `1e20` 量级极值坏数，验证耗时与峰值内存不超过现行基准。
- `python3 -m ge_czochralski.cli fault-replay`：执行五态等价性对拍、离群隔离、迟到撤回及版本回滚脏批次隔离验证。
- `python3 -m ge_czochralski.cli serve --host 0.0.0.0 --port 18600`：启动多线程 HTTP 服务。

### 3.2 HTTP 端点
- `GET /healthz` -> `200 {"status": "ok", "active_version": "..."}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/ingots/batches` -> 请求体含 `batch_id`, `ingot_id`, `rule_version`, `window_start`, `window_end`, `batch_size`, `samples`；返回对齐归约结果、隔离判定与最新检查点。
- `GET /api/ingots/checkpoints?ingot_id=<id>` -> 返回晶锭检查点、已提交批次数与隔离/撤回统计。
- `POST /api/ingots/versions/rollback` -> 请求体含 `target_version`、`reason`；回滚激活版本并返回生效版本信息。
- `POST /api/ingots/reconcile` -> 请求体含 `ingot_id`, `samples`, `microbatch_size`；执行五态等价性对拍与账本一致性对账。

## 4. 未来扩展契约预留

后续迭代可在 `committed_batches` 扩展多炉群租约字段，在 `POST /api/ingots/reconcile` 增加历史时间窗区间批量重放参数，现有字段保持向后兼容。
