# #1097–#1107 Review 意见与设计文档的覆盖关系

截至 2026-12-07，11 个 PR 上的 **102 条可见意见**归并为 **36 类**。原始意见包含 93 条 inline 线程首条与 9 条有实质内容的总体 review/PR 评论。其中 67 条来自人工 reviewer，35 条来自 review bot。作者回复、同一线程的跟进、单独的 `/pr-review` 触发命令和空 review 不计。

| 口径 | 合计 | 明确覆盖 | 部分覆盖 | 未找到对应要求 |
| --- | ---: | ---: | ---: | ---: |
| 去重后的问题类型 | 36 | 24 | 7 | 5 |
| 原始意见 | 102 | 68 | 19 | 15 |
| 其中人工 reviewer | 67 | 33 | 19 | 15 |
| 其中 review bot | 35 | 35 | 0 | 0 |

## 核对口径

- **明确覆盖**表示能指出具体要求或可直接操作的示例。**部分覆盖**表示文档有原则，但 review 增补了选择、做法或具体范围。**未找到**表示本次资料范围内没有具体要求。每条原始意见只算一次，复合意见按其中覆盖最低的一项归类。相同问题在多条线程出现时，只在问题类型中记一类。
- 资料范围是 Todobe 的三份中文笔记（`7d6194e`）、上游 review skill 及其两份英文参考、#887、#896 和贡献指南、#972，以及配套的 #870 和测试指南。GitHub 文件按上游 `main` 的 `8c02784` 核对，#980 对 skill 的改动主要是 review 输出规则。统计衡量这组资料能否预先回答问题。 [资料索引](./README.md#上游资料) · [#980](https://github.com/sgl-project/sgl-kernel-npu/pull/980)
- **更新资料后的变化**。#1141 另外增加了 AscendC 教程和 CMake 参考。这两份资料覆盖了异步存储生命周期和一部分联合命名约定。将它们纳入后，两类可从未覆盖改为部分覆盖，合计 **24 类明确、9 类部分、3 类未覆盖**。仍需保留具体的 caller/adapter 责任分配，以及本次各标识和文件名对齐的经验。 [#1141](https://github.com/sgl-project/sgl-kernel-npu/pull/1141) · [AscendC 教程](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/ascendc_operator_tutorial.md) · [CMake 参考](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/csrc_operator_cmake.md)

## 各 PR 原始意见

| PR | 合计 | 明确 | 部分 | 未覆盖 |
| --- | ---: | ---: | ---: | ---: |
| [#1097](https://github.com/sgl-project/sgl-kernel-npu/pull/1097) | 5 | 5 | 0 | 0 |
| [#1098](https://github.com/sgl-project/sgl-kernel-npu/pull/1098) | 5 | 4 | 0 | 1 |
| [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099) | 16 | 11 | 3 | 2 |
| [#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100) | 7 | 6 | 0 | 1 |
| [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101) | 15 | 12 | 2 | 1 |
| [#1102](https://github.com/sgl-project/sgl-kernel-npu/pull/1102) | 5 | 4 | 0 | 1 |
| [#1103](https://github.com/sgl-project/sgl-kernel-npu/pull/1103) | 3 | 2 | 0 | 1 |
| [#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104) | 12 | 6 | 2 | 4 |
| [#1105](https://github.com/sgl-project/sgl-kernel-npu/pull/1105) | 5 | 5 | 0 | 0 |
| [#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106) | 16 | 7 | 6 | 3 |
| [#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107) | 13 | 6 | 6 | 1 |

## 明确覆盖

| 意见类型 | 上游依据 | 原评论 |
| --- | --- | --- |
| 公共入口按新架构注册 | Skill §5；贡献指南 §3；算子架构「注册对象与状态」。 | [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4725812642) |
| 从 domain 包导出公共函数 | Skill §5；算子架构「查表分发与延迟加载」给出 `__init__.py` 和 `__all__`。 | [#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763477573)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763772632)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4763655264) |
| 缓存延迟加载的后端函数 | Skill §5；算子架构「查表分发与延迟加载」。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726137993)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726213803) |
| 全代际注册意图与实际限制 | Skill §5；贡献指南 §3；算子架构「支持范围声明」。省略代际参数表示对所有已知代际开放注册，仍需实测证据。 | [#1105](https://github.com/sgl-project/sgl-kernel-npu/pull/1105#discussion_r4763325573)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1105#discussion_r4763481786) |
| 补独立 torch_native、API 文档和标准单测 | Skill §1、§4、§6；贡献指南 §2、§4、§6；Triton 迁移指南 §2、§4、§5。 | [#1102](https://github.com/sgl-project/sgl-kernel-npu/pull/1102#discussion_r4725821230)、[#1103](https://github.com/sgl-project/sgl-kernel-npu/pull/1103#issuecomment-7235259446) |
| 测试走公开 API 和正确的测试工具导入 | Skill §6；测试架构 §1、§2；贡献指南 §4。包括对 legacy 顶层 `utils` 的错误依赖。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4725349869)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726137984)、[#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4763544042) |
| pytest 参数化、描述性 ID、控制默认矩阵规模 | Skill §6；贡献指南 §4；测试架构 §3。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726137991)、[#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4738613873)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4763466744)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726213797) |
| 补充覆盖放 extra_checks | Skill §6；英文测试架构 §3；测试指南「Supplementary checks」。保留生产场景及必要边界的默认回归。 | [#1097](https://github.com/sgl-project/sgl-kernel-npu/pull/1097#discussion_r4794163129)、[#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4763401146)、[#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4763424869) |
| 按框架读取 impl_ref 和 skip-acc-check | 英文测试架构 §3；测试指南「Core helpers」。自定义对拍也要使用配置并遵循 skip 策略。 | [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4738613866)、[#1105](https://github.com/sgl-project/sgl-kernel-npu/pull/1105#discussion_r4763325580)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1105#discussion_r4779232616) |
| 使用 conftest 设置的设备和后端检查 | 测试架构 §3、§4；测试指南「Run tests」。测试参数只保留算子输入设置，后端可用性由公共工具处理。 | [#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4779270997)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4821317706)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4821326430) |
| 覆盖已承诺的可选参数和默认分支 | 贡献指南 §4、§7；迁移指南 §6「参数组合」。 | [#1098](https://github.com/sgl-project/sgl-kernel-npu/pull/1098#discussion_r4725217265) |
| 精度优先、性能采集、解释自定义对拍 | Skill §6；贡献指南 §4、§5、§7；#870。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726137985)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726137987)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726213796)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4821338495) |
| 测试文件名对应公共算子 | 贡献指南 §4；Triton 迁移指南 §4。 | [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4738613860) |
| 在目标代际验证声明支持的实现 | 贡献指南 §5；Triton 迁移指南 §6。包括已声明的 `torch_native` 和 arch35。 | [#1097](https://github.com/sgl-project/sgl-kernel-npu/pull/1097#discussion_r4726099609)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1097#discussion_r4781136251)、[#1098](https://github.com/sgl-project/sgl-kernel-npu/pull/1098#discussion_r4725264774)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1098#discussion_r4781158301)、[#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4725330795)、[#1102](https://github.com/sgl-project/sgl-kernel-npu/pull/1102#discussion_r4738542108)、[#1105](https://github.com/sgl-project/sgl-kernel-npu/pull/1105#discussion_r4763709555)、[#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763537917) |
| 支持表三态和已验证状态 | Skill §1；贡献指南 §6。旧架构快照的「未实现」示例以当前 skill 为准。 | [#1097](https://github.com/sgl-project/sgl-kernel-npu/pull/1097#discussion_r4725066464)、[#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726137996)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726213799)、[#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763477582)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4763655267) |
| 双语一致、文档和索引跟随代码 | Skill §1；贡献指南 §6；算子架构「API 文档管理方法」。覆盖 API 索引遗漏后端、双语行为缺失、对应文档随测试变动同步。 | [#1098](https://github.com/sgl-project/sgl-kernel-npu/pull/1098#discussion_r4725217264)、[#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726137999)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726213801)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#issuecomment-7404445157) |
| 签名、单独返回值表及完整张量约束 | Skill §1、§5；贡献指南 §1、§6。默认后端名称、页大小约束、可合法输入范围和 docstring dtype/shape 要和实现吻合。 | [#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4725351667)、[#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4738613838)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4738613854)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726213808)、[#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763477587) |
| 每个实现单列 backend 二级标题 | Skill §1；贡献指南 §6。 | [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4738613844) |
| 量化与反量化数值转换规则 | 贡献指南 §1、§6；算子架构「算子文档结构」。说明 scale、offset、舍入和饱和规则中实际涉及的部分。 | [#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4763655284) |
| 测试验证和性能证据放 PR 描述 | Skill §1；贡献指南 §6、§7。公共 API 页填契约和支持表，PR 验证命令对应最新测试路径。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#pullrequestreview-6110978334)、[#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4763419921)、[#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4763482825)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#pullrequestreview-6096706287)、[#1102](https://github.com/sgl-project/sgl-kernel-npu/pull/1102#discussion_r4763583750)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1102#pullrequestreview-6096719290)、[#1103](https://github.com/sgl-project/sgl-kernel-npu/pull/1103#pullrequestreview-6096722849)、[#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763789415) |
| launch 前拒绝越界契约输入 | 贡献指南 §5；Triton 迁移指南 §6。 | [#1097](https://github.com/sgl-project/sgl-kernel-npu/pull/1097#discussion_r4725066460)、[#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4725351662) |
| 合法输入扩大造成 UB 超限 | Skill §3。需要自适应分块或明确限制，检查实际中间张量规模。 | [#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4725351665) |
| 解释非显然 tile 和分派阈值 | Skill §3 对非显然常量来源的说明覆盖这条要求，具体阈值依据用同口径实测。 | [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4738613880) |
| 使用仓库格式规则并避免顺带改共享配置 | 贡献指南 §7；Skill §7。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4725326541) |

## 部分覆盖

| 意见类型 | 已有原则和 review 补充 | 原评论 |
| --- | --- | --- |
| 专门为 auto 注册分派入口 | 算子架构允许独立选择函数；#1101 补充由谁决定 `triton` 与 `triton_small_page`。 | [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4763523507) |
| 合并同算子的用例，裁掉低价值独立测试 | 贡献指南 §4 定义文件路径，Skill §4、§6 定义独立参考和重要边界；未规定每个算子一律只有一个测试文件或一律删除独立 oracle 自检。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4725335346)、[#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4763537840)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4763652185)、[#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763785501)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763800986)/[3](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4779283696)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4763747029)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4763764002)/[3](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4779299737)/[4](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4821338495) |
| 比较 vendor 算子前核对完整语义 | Skill §4、§6 要求独立参考与同一公开语义；#1099 明确 LIM 的额外驻留状态与 copy plan，也说明哪里可复用 LI 作为子结果参考。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4725365922) |
| graph replay 的缓冲区恢复和逐步独立对拍 | Skill §6 与英文测试架构 §3 覆盖隔离、可变状态及重置；未细化 warmup/capture 后的恢复和每次 replay 的对拍顺序。 | [#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4821338495) |
| 源代码来源和附带文件的用途 | 贡献指南 §1 要保留归属和许可；未规定 provenance JSON 的名称、存放或具体用途。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4725301150)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726193355) |
| 代码使用 arch35，验证写实际型号 | 贡献指南 §5、§6 要求架构表和实际软硬件；未列 A5 文件名禁用或用 `950DT`/`950PR` 代替笼统型号的规则。 | [#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763778479)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4779275914)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4763738687)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#issuecomment-7331984266) |
| AscendC OpDef 输出与真实写回一致 | 贡献指南 §1、§6 覆盖输出和原地语义；这份材料未展开 OpDef、绑定和当前实现之间的具体检查。 | [#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4797808235) |

## 未找到对应要求

| 意见类型 | 资料边界 | 原评论 |
| --- | --- | --- |
| Triton 动态尺寸避免不必要 JIT 特化 | Skill §3 的常量说明与 UB 检查未涉及 JIT 缓存键、`tl.constexpr` 或动态标量如何控制特化。 | [#1098](https://github.com/sgl-project/sgl-kernel-npu/pull/1098#discussion_r4725281842)、[#1100](https://github.com/sgl-project/sgl-kernel-npu/pull/1100#discussion_r4763450309)、[#1102](https://github.com/sgl-project/sgl-kernel-npu/pull/1102#discussion_r4763578564)、[#1103](https://github.com/sgl-project/sgl-kernel-npu/pull/1103#discussion_r4763625196) |
| 跨 stream 所有权和 record_stream | 所列材料未展开跨流所有权和 `record_stream` 的适用条件。#1141 的 AscendC 教程后来补了异步存储生命周期的解释。 | [#1099](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4726138724)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1099#discussion_r4738280049)、[#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4726200203) |
| AscendC 文件、ID、CANN_OP_TYPE 与 PyTorch 名称对齐 | Skill §2 说明目录层级和入口核对。#1141 的 CMake 参考后来给了 `CANN_OP_TYPE` 与 OpDef 的对应关系和联合命名示例。 | [#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4782011583)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#discussion_r4782383865)、[#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4763524433)/[2](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#discussion_r4797600832)、[#1107](https://github.com/sgl-project/sgl-kernel-npu/pull/1107#discussion_r4798007961) |
| 在 PR 中附单算子构建墙钟耗时 | 贡献指南 §7 要求正确性和运行性能；未要求 `python setup.py` 单算子编译/打包耗时。 | [#1104](https://github.com/sgl-project/sgl-kernel-npu/pull/1104#pullrequestreview-6166284298)、[#1106](https://github.com/sgl-project/sgl-kernel-npu/pull/1106#pullrequestreview-6143327162) |
| auto 直接调用 _auto_impl 的放置位置 | 算子架构讲 registry 分派和可单独注册 auto；未要求这次 review 指定的公共函数直接分支和位置。 | [#1101](https://github.com/sgl-project/sgl-kernel-npu/pull/1101#discussion_r4780830386) |

下次准备 PR 时，直接用 [实战 review 检查项](./review-lessons.md) 对照调用点、测试和提交证据。
