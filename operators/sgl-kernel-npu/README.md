# sgl-kernel-npu 算子开发

路径 `.opencode/skills/pr-review/SKILL.md` 相对于算子仓根目录。提交前先读 skill、两份英文架构参考、贡献指南相关章节和测试指南。实际验收以目标分支的 registry、测试工具和构建规则为准。

- [实战 review 检查项](./review-lessons.md) · 容易遗漏的操作和 #1097–#1107 的具体案例。
- [#1097–#1107 文档覆盖核对](./review-coverage-1097-1107.md) · 102 条意见、36 类问题及逐条出处。

## 上游资料

| 需要核对什么 | 来源 |
| --- | --- |
| 开发与审查的现行约定 | [PR review skill](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/pr-review/SKILL.md) · [算子贡献指南](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/contribution_guide.md) · [测试指南](https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/README.md) |
| 重构范围和合入记录 | [#887 重构路线图](https://github.com/sgl-project/sgl-kernel-npu/issues/887) · [#869 算子架构](https://github.com/sgl-project/sgl-kernel-npu/pull/869) · [#870 测试框架](https://github.com/sgl-project/sgl-kernel-npu/pull/870) · [#896 双语贡献指南](https://github.com/sgl-project/sgl-kernel-npu/pull/896) · [#972 PR review skill](https://github.com/sgl-project/sgl-kernel-npu/pull/972) |
| 英文架构参考 | [Operator Architecture](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/pr-review/references/ARCHITECTURE_PROPOSAL_EN.md) · [Test Architecture](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/pr-review/references/TESTS_ARCHITECTURE_PROPOSAL_EN.md) |
| Todobe 的中文设计笔记 | [设计笔记仓](https://gitcode.com/Todobe_/sgl-kernel-npu-dev-notes) · [算子架构](https://gitcode.com/Todobe_/sgl-kernel-npu-dev-notes/blob/main/docs/ARCHITECTURE_PROPOSAL.md) · [测试架构](https://gitcode.com/Todobe_/sgl-kernel-npu-dev-notes/blob/main/docs/TESTS_ARCHITECTURE_PROPOSAL.md) · [Triton 迁移](https://gitcode.com/Todobe_/sgl-kernel-npu-dev-notes/blob/main/docs/TRITON_OPERATOR_MIGRATION_GUIDE.md) |
| AscendC 集成和构建 | [#1141 构建文档更新](https://github.com/sgl-project/sgl-kernel-npu/pull/1141) · [AscendC ELU 教程](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/ascendc_operator_tutorial.md) · [csrc CMake 参考](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/csrc_operator_cmake.md) · [构建指南](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/build.md) |

中文和英文架构的主干相同。英文测试架构另外写清了 `extra_checks` 及手写对拍的 `make_executor`、状态重置、跳过精度等流程。硬件表按当前 skill 的三种状态填写。未实现的后端省略，指定架构实测通过后再写 `Supported`。 [英文测试架构](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/pr-review/references/TESTS_ARCHITECTURE_PROPOSAL_EN.md) · [PR review skill](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/pr-review/SKILL.md#1-documentation)
