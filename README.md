这是一个多 Agent 协同开发自动化系统，它包含这些核心能力：
多角色 Agent：PM、架构师、开发、测试、审查、DevOps、文档工程师
自动流程：需求拆解 → 架构设计 → 并行开发 → 测试 → 审查 → 修复循环 → 文档生成
工具沙箱：只能读写 workspace 内文件，防止路径逃逸
文件自动生成/覆盖/追加
命令执行白名单与超时控制
SQLite 持久化：记录 run、message、artifact、command 输出
自动生成 .madev 工作目录、报告、快照
支持 Mock 离线模式，也支持 OpenAI 兼容接口真实调用模型
CLI 命令：init、run、inspect、agents



运行方式：
python multi_agent_dev.py init -w ./demo_project
python multi_agent_dev.py run \
  -w ./demo_project \
  -r "开发一个带测试的 CLI 待办事项系统"
