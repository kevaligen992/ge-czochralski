> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 锗单晶直拉炉热屏氧炭夹杂浓度微批分片聚合与数值对齐系统 (`ge_czochralski`)

面向锗单晶直拉（Ge-Czochralski）热屏多温区在线采样场景，提供分片微批打包、特征归一化、确定性精确十进制归约、拉晶梯度步进累积、离群炉片隔离与迟到分片撤回、SQLite WAL 版本账本以及跨模式对账校验能力。项目仅依赖 Python 3.11 标准库，无需安装任何第三方包。

## 本地快速验证与命令行用法

在项目根目录下直接通过标准库运行全量单元测试与命令行诊断工具：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

运行内置演示流水线、性能与内存基准以及多形态等价性回放：

```bash
PYTHONPATH=src python3 -m ge_czochralski.cli demo
PYTHONPATH=src python3 -m ge_czochralski.cli bench --items 1000 --batch-size 32
PYTHONPATH=src python3 -m ge_czochralski.cli bench --items 1000 --batch-size 32 --inject-extremes
PYTHONPATH=src python3 -m ge_czochralski.cli fault-replay
```

启动本地 HTTP 服务（默认监听 `0.0.0.0:18600`）：

```bash
PYTHONPATH=src python3 -m ge_czochralski.cli serve --host 127.0.0.1 --port 18600
```

## 系统架构与模块边界

源码位于 `src/ge_czochralski/`，七个业务子包按照严格无环依赖组织，且跨包访问仅通过公开契约（`contracts.py`）与服务门面（`service.py`）进行：

- `ingot_ledger`：SQLite WAL 晶锭检查点账本、缩放与裁剪规则版本管理、批次幂等去重、原始偏差判定缓存、乐观锁版本校验以及隔离/撤回/漂移门限状态记录表。
- `puller_intake`：多炉次测点按严格左闭右开拉晶时间窗 `[start, end)` 归属、分片微批切分与定长空槽填充掩码构造。
- `dopant_norm`：氧炭夹杂浓度与热场梯度跨批特征缩放、传感哨兵值与空槽零贡献屏蔽、零方差保护及对数域稳定比率计算。
- `crucible_reduce`：基于规范化晶锭测点键排序的精确十进制分块归约器（含溢出饱和 `safe_quantize` 兜底），保证逐条、微批、合批、乱序与填充多分片五种形态下的统计量完全一致。
- `thermal_accum`：拉晶梯度步进累积、热场权重裁剪、衰减系数按规则版本调度以及检查点乐观锁落库。
- `inclusion_guard`：跨批氧炭浓度偏差门限裁决、连续同向工艺偏移确认与自适应锚点、离群炉片降权隔离、同批重试原判定幂等回放、迟到分片补偿撤回以及版本回滚后的脏批次拦截（临界区串行化，并发上报与配方回滚不串版）。
- `puller_audit`：批前后氧炭浓度一致性对账摘要、乱序分批与整炉入账等价校验、五态等价性对拍器与线性复杂度吞吐/内存基准（含极值坏数基准）。

详细设计文档见 [docs/DESIGN.md](docs/DESIGN.md)，接口与数据契约见 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 服务接口概览

服务内置 `ThreadingHTTPServer`，提供以下探针与业务路由：

- `GET /healthz`：服务存活与账本连接健康状态检查。
- `GET /routes`：返回全部已注册的 HTTP 方法与路径清单。
- `POST /api/ingots/batches`：提交一组直拉炉测点批次，执行时间窗切分、缩放、确定性归约、离群评估并写入检查点。
- `GET /api/ingots/checkpoints`：按 `ingot_id` 查询当前检查点状态、修订号、激活规则版本与隔离计数。
- `POST /api/ingots/versions/rollback`：将激活规则版本回滚至指定目标版本，后续陈旧版本批次将被自动拦截。
- `POST /api/ingots/reconcile`：触发五态等价性对账校验并返回确定性摘要指纹与最大偏差。

## 可选容器化运行方式

如需在隔离容器中启动 HTTP 服务，可使用项目内置的精简镜像配置：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18600/healthz
docker compose down --remove-orphans
```
