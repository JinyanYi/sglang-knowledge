# sgl-kernel-npu 实战 Review 检查项

这些检查从 #1097–#1107 的 review 和修复中归纳。上游规范及每条意见的出处见 [资料索引](./README.md#上游资料) 和 [覆盖核对](./review-coverage-1097-1107.md)。

## Triton 动态形状和 auto 分派

- 按 SGLang 调用点判断 batch、有效行数、页表列数和 stride 是否随请求变化。只有参与 tile 形状、`tl.arange`、静态分支等编译期结构的值才有保留 `tl.constexpr` 的理由。动态场景先验证正确性，再看同一进程内变化的实际输入是否新增编译版本。给异常缓存增长留编译哈希或编译记录。 [#1098 页表列数](https://github.com/sgl-project/sgl-kernel-npu/pull/1098#discussion_r4725281842) · [#1100 batch](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4763450309) · [#1102 batch](https://github.com/sgl-project/sgl-kernel-npu/pull/1102#discussion_r4763578564) · [#1103 行数](https://github.com/sgl-project/sgl-kernel-npu/pull/1103#discussion_r4763625196)
- 算子能基于现有入参决定后端时，优先把策略放在算子层。#1101 的 `auto` 直接走 `_auto_impl` 是该算子的 review 结论。显式后端仍通过 registry。说明阈值的单位和依据，验证临界两侧及旧调用语义。#1101 的 200 是新增页数，和每页槽位数是两个参数。 [#1101 分派建议](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4763523507) · [直接调用建议](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4780830386)

## 跨流与 AscendC 集成

- 从框架调用一路跟到 adapter 和 launch，记下每个 buffer 的创建流、消费流和释放责任。事件或 wait 建立执行顺序，`record_stream()` 处理 allocator 对其他流仍在使用的存储的跟踪。#1099/#1104 移除了 adapter 中的调用，由框架调用方负责跨流 tensor 的生命周期。自己的算子如果切换了流，按实际读写路径说明排序和存储存活的依据。 [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4738280049) · [#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726200203)
- 从目录名对照 CMake `ID`、`CANN_OP_TYPE`、OpDef、生成的 ACLNN 符号和 PyTorch 注册名。#1104/#1106 的意见要求对齐算子名，并给 CANN 类型加 `Sgl` 前缀。kernel 源文件按同域习惯命名。合并了 OpDef、推导和 tiling 的文件用算子名。核对每个 OpDef 输出对应真实返回或原地写回的哪块存储。 [#1104 命名](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4782011583) · [#1106 CANN 命名](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763524433) · [#1106 输出](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4797808235) · [#1107 host 文件](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4798007961)
- AscendC PR 补单算子的 `python setup.py` 构建命令和墙钟耗时。若命令还编译 adapter 或打包 wheel，按整个命令耗时报告。代码、用例 ID 和支持表用 `arch22` / `arch35`，验证可注明实际设备 `950DT` 或 `950PR`。说明新引入的来源文件有什么用途，并保留必须的版权与许可。 [#1104 构建耗时](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#pullrequestreview-6166284298) · [#1106 设备命名](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4779275914) · [#1104 来源文件](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726193355)

## 回归用例和证据

- 同一公开算子的生产、必要边界和补充用例优先集中在 `test_<operator>.py`，给参数写具体场景 ID。扩展矩阵和非关键反例放 `extra_checks`。若公共入口在分派前就拒绝这个输入，每种错误测一次即可。独立 `torch_native` 继续用于设备对拍；如果单独的 CPU 用例只验证人为构造的 helper 场景，先找它能暴露的真实设备或参考实现问题。 [#1100 extra_checks](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4763424869) · [#1104 合并测试](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4763652185) · [#1106 自检](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763800986)
- 用 conftest 选卡，后端和参考读取 `--impl`、`--impl-ref`。Eager 优先走 `check_accuracy` 再走 `check_performance`，有原地更新时给 `mutable_kwargs` 或自行隔离缓冲区。手写精度流也要支持 `--skip-acc-check`。当用例还有状态转换或 replay 需要验证时，跳过参考计算后仍执行被测路径。 [#1105 参考配置](https://github.com/sgl-project/sgl-kernel-npu/pull/1105#discussion_r4779232616) · [#1106 选卡](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4779270997) · [#1107 参数化和对拍](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4821338495)
- Graph 测试需要在 warmup/capture 后恢复被改写的初始缓冲区。让实际 graph replay 和独立参考各自推进，逐步比较输出及写回状态。用 eager 自己重跑被测实现会漏掉 graph replay 的错误。#1107 保留 Q1/Q4 graph 精度以及 Q1/Q4 eager 和 sparse miss 的性能。 [#1107 graph 对拍](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4821338495)
- PR 描述保留实测提交、芯片、实现和参考组合、最新测试命令及性能表。#870 默认按设备任务耗时统计，以同等状态、输入和计时口径对比。中英文 API 页保留长期契约、每个后端的约束及三态支持表。 [#1099 更新测试路径](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#pullrequestreview-6110978334) · [#870 性能口径](https://github.com/sgl-project/sgl-kernel-npu/pull/870)
