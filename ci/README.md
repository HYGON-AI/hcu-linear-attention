# 算子 CI 配置

工作流直接按以下 Runner 标签调度，无需在仓库 Variables 中额外配置 `CI_*_RUNNER`：

| Runner 标签 | 任务与依赖 |
| --- | --- |
| `hygon-cpu` | Stage 0（Host ABI、VRAM、Gate 1）、`package` 合包及 `release.yml` 发布：Linux x86_64，CMake、C/C++、Python 3.10+、NumPy、PyTorch CPU、pytest、`gh` CLI、可执行 `ci/install_formal.sh` 拉取安装 `hcu-asm-verify`（提供 `hcu-formal-accept`），挂载共享暂存目录 `/ci_public/hcu-linear-attention/hcu-wheel-staging` |
| `hygon_bw1100_1card` | Stage 1/2/3（`gfx938`）：仅暴露一张 gfx938，ROCm 7、Clang 22、匹配的 PyTorch HIP、Python 3.10+、venv、pip、setuptools、wheel、unzip、binutils、pytest、NumPy、可执行 `ci/install_formal.sh` 拉取安装 `hcu-asm-verify`，挂载共享暂存目录 |
| `hygon_bw1000_1card` | Stage 1/2/3（`gfx936`）：仅暴露一张 gfx936，软件环境同上 |
| `ubuntu-latest` | GitHub 托管控制节点，用于 `reset-approval` 和 PR `summary` 汇总评论 |

Gate 1/2 阶段会通过 `ci/install_formal.sh` 拉取 `https://github.com/HYGON-AI/hcu-asm-verify.git` 并安装 `hcu-formal-accept`（依赖 Python 3.10+、NumPy 和 Z3），检测到阻断风险时返回非零。工具链根目录由节点设置 `ROCM_PATH`，默认 `/opt/rocm`，应包含 `.info/version` 和 `llvm/bin`。可用 `HCU_LA_BUILD_JOBS` 调整编译并行度，默认 8。

真卡节点需支持 `flock`、GNU `timeout`、`dmesg --since`。将同一卡的容器挂载到同一宿主机锁目录，默认为 `/var/lock`，可用节点环境变量 `HCU_LOCK_DIR` 指定。锁覆盖探针、测试和日志增量检查。驱动日志读取失败会阻断验收。单独出现 `UMC_RAS` 时告警，通知运维排查后可重跑。伴随算子故障或测试失败时仍会阻断。

## 公开仓安全设置

- 使用一次性隔离节点，作业结束后销毁。控制节点与执行 PR 代码的节点分开。不要向测试环境注入发布凭据。
- `operator-ci.yml` 通过 `pull_request_target` 运行主分支上受信任的工作流定义。所有 PR（含 Fork）默认不调度自建节点，每次须由仓库维护者审阅 diff 后添加 `ci-run` 标签触发（如需附带性能 A/B 对比，先加 `ci:perf` 再加 `ci-run`）。
- PR 检出 `refs/pull/<N>/head` 后会强制校验 `HEAD == pull_request.head.sha`，防止打标后偷换代码；PR 有新提交（`synchronize`）时不会触发 CI，仅自动移除旧的 `ci-run` 标签，方便维护者复审后直接重新打标。
- `summary` 作业在 `ubuntu-latest` 上执行并更新单条汇总评论，不检出 PR 代码；`checks` 作业全程只读权限且无密钥。普通任务使用无密钥的 `operator-ci` 环境。
- 保护 main 和发行标签。控制节点只处理报告和制品，发布作业不检出或运行制品中的代码。

## 触发与验收

1. `operator-ci.yml` 在 PR 和 main 推送时调用 `nightly-roofline.yml` 中共用的只读检查。先在 main 成功运行一次，产生保留 21 天的基线。改动 `csrc/` 或带 `ci:perf` 的 PR 会从最近成功的 main 推送下载基线。基线缺失或过期时先重新运行 main 构建。
2. 双架构编译与 Gate 2 均通过后，在 `hygon-cpu` 合并打包为单个双架构 Wheel（内嵌 `lib/gfx938/libhcu_linear_attn.so` 与 `lib/gfx936/libhcu_linear_attn.so`，运行时按当前卡型自动选载），再调度双真卡验收。测试二进制、动态库、Wheel 和 SDK 均有 SHA-256 清单，真卡验收前后均校验清单，成功后留存清单摘要。每轮 A/B 分别记录冷启动和稳态延迟，以两轮均值之比判定，超过 3% 告警，超过 5% 阻断。
3. `nightly-roofline.yml` 每日北京时间 02:17 或手动执行完整检查及全量 Roofline，性能报告保留 30 天。
4. 先修改 `python/hcu_linear_attn/__init__.py` 的 `_DEFAULT_VERSION`。在 main 上手动运行 `release.yml` 且保留 `draft=true` 可以演练。正式发布推送匹配版本的 `vX.Y.Z` 或 `vX.Y.ZrcN` 标签，也可选中该标签手动运行并取消 draft。RC 自动标记为预发布。演练创建的是实际草稿，正式发布前需处理同名草稿。
5. 发布作业比对双卡验收摘要、版本和提交，上传一份双架构通用 Wheel（`+rocm7`）、两份 C/C++ SDK 和 `SHA256SUMS.txt`。下载后运行 `sha256sum -c SHA256SUMS.txt`，直接 `pip install` 该 Wheel 即可自动适配 `gfx938` / `gfx936`。

本地可运行 `python3 -m unittest discover -s ci -v` 和 `python3 gates/check_asm_gates_gfx938.py --self-test`。部署后在测试分支验证危险样本会在上卡前被拒绝，模拟真卡测试超时并检查下一任务能否获得文件锁。
