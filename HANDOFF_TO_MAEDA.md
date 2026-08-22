# Handoff:数据清理器 → MAEDA 集成

写于 2026-08-12,起因是一场关于 `agentic-data-cleaner-v2` 还有没有存在必要的
grill-me 拷打。结论:作为独立的通用清洗器没有必要,但作为 MAEDA 的 Data
Cleaner MCP 子系统有明确存在理由——前提是真的把它接通,而目前还没接通。这份
文件是下一次打开 `~/MAEDA` 时的起点。

**这是一份三个项目共用的 handoff。** 涉及 `agentic-data-cleaner-v2`、
`~/MAEDA`、`~/rag-framework`(MAEDA 架构图里的 RAG-MCP-Server,它自己也有一份
`~/rag-framework/HANDOFF_MAEDA_INTEGRATION.md`)。最后一节跟三个项目都有关,
不管现在开的是 MAEDA 还是 RAG 的会话,都该讨论,不只是清洗器自己的事。

**执行顺序与分工的唯一权威是 `~/ECOSYSTEM_INTEGRATION_PLAN.md`(v3)**,本文件
只提供背景论证与本仓库侧的细节;两者冲突时以那份计划为准。下文提到的
C1-C5(本仓库改动项)、M1-M8(MAEDA 改动项)、TB0-TB6(必须多方同步的 touch
base 节点)都是那份计划里的编号。

## 触发这次讨论的发现

`~/MAEDA/README.md` 目前是这么写 Data Cleaner MCP 的:

> Currently exercised 0% of the time in this environment — Data Cleaner and
> RAG-MCP-Server have never been reachable here, so every run falls back to a
> local pandas profiler and skips RAG enrichment.

这句话就是要解决的真问题。下面所有内容都是为了它服务的。

## 拷打过程中发现的根因(尚未修复)

**端口不一致,已核实,证据确凿:**

- `~/MAEDA/src/config/settings.py:34-35` —— `data_cleaner_mcp_url` 默认是
  `http://localhost:8001`。
- `mcp_server/mcp_app.py:724-725`(本仓库)—— HTTP transport 默认端口是
  **8000**。

如果从没人在 8001 上启动过清洗器的 HTTP 服务(或者没把
`DATA_CLEANER_MCP_URL` 改成指向 8000),MAEDA 每次调用都会在
`~/MAEDA/src/mcp_client/fallback.py` 里撞上 `MCPConnectionError`,静默 fallback
到 pandas。光这一条就足够解释"从未接通"。先查这个,别急着怀疑架构有问题。

**参数名不一致,已核实(2026-08-13 三方协商时逐行核过,不需要再跑真实调用确认):**

- `~/MAEDA/src/mcp_client/data_cleaner.py` 调工具时传的是 `{"path": path}`。
- 本仓库对外暴露的工具(`mcp_server/mcp_app.py:105,176,302,466`)接收的参数名是
  `dataset_path`,不是 `path`,而且没有默认值,是必填参数。

后果链是确定的:FastMCP 在参数校验层直接拒绝请求,返回 `isError=True` 的工具级
错误(不是连接错误);MAEDA 的 `MCPClient.call_tool` 看到 `isError` 抛
`MCPToolError`;而 `fallback.py` 只捕获 `MCPConnectionError`——所以这不是静默
fallback,而是未捕获异常从 `connect_and_profile_node`(`nodes.py:168`,该行外
面没有 try/except)直接崩掉整条 pipeline。和端口问题并列,这是"从未接通"的另
一条根因。

## 工具契约——名字已对齐,类型和 plan 格式有四处错配

MAEDA 需要的四个工具在本仓库里已经存在,名字对得上:

| MAEDA 期望的(`data_cleaner.py`) | 本仓库(`mcp_app.py`) | 行号 |
|---|---|---|
| `profile_dataset(path)` → `DataQualityReport` | `profile_dataset(dataset_path)` | 105 |
| `get_cleaning_plan(path)` → `CleaningPlan` | `get_cleaning_plan(dataset_path, planner_mode)` | 176 |
| `clean_dataset(path, plan?)` → `CleaningResult` | `clean_dataset(...)` | 302 |
| `validate_quality(path)` → `QualityValidation` | `validate_quality(dataset_path)` | 466 |

但 2026-08-13 逐字段核实后,"形状也对得上"这个结论不成立——有四处类型/结构错配:

1. **`quality_issues`**:服务端返回的是**字符串列表**(如 `"missing_values"`),
   MAEDA 的 `models.py:43` 按 dict 调 `i.get("severity")`,真实数据下抛
   `AttributeError`——而这正是 `has_critical_issues` 也就是清洗循环的触发开关。
2. **`estimated_impact`**:服务端是 dict(`confidence`/`risk_level`/
   `produces_diff`),MAEDA 按 str 处理。
3. **`changes_summary`**:服务端是 dict(scorecard 指标、data_versions 等),
   MAEDA 按 str 处理。
4. **`clean_dataset` 的 `plan` 参数**:MAEDA 的 `CleaningPlan.to_dict()` 生成的
   结构过不了服务端 `validate_plan`(缺 `intent`/`step_id`/`mcp_tool`/
   `effects`/`guards`),不管怎么序列化都不行。

所以这不只是"先把线接对"——类型层面也要修。修法已定案,见下一节。

## 已达成的契约决定(2026-08-13 三方协商 + 审核定案)

- **参数名与类型**:MAEDA 侧把 `{"path": ...}` 全部改为 `{"dataset_path": ...}`,
  并修正上面三处类型标注(`quality_issues` 相关逻辑按 list[str] 处理、
  `estimated_impact` 改 dict、`changes_summary` 改 dict)。
- **`has_critical_issues`(C1)**:本仓库在 `profile_dataset` 返回值里新增顶层
  字段 `has_critical_issues: bool`(基于已有的质量分数阈值逻辑),替代 MAEDA 现
  在按 `severity` 猜的判断。**语义为临时 v1**:仅覆盖结构性问题(缺失率/重复/
  异常值),**在 TB4 冻结之前不是稳定契约**。评审指出的顺序冲突成立——阶段 1
  实现的这套触发语义会在阶段 2 的 TB4 被重新定义。裁定的折中是:C1 照常实现,
  字段名保持不变(改名本身就是二次契约 churn),**TB4 提前为阶段 2 首项**,冻
  结后在同名字段下更新实现。
- **plan 往返路径废弃(定案已升级)**:MAEDA **不再调用 `get_cleaning_plan`**
  ——不只是不传 `plan` 参数,而是整个工具都不在集成路径上,避免"展示一个计划、
  执行另一个计划"的双重规划污染 decision trace。执行计划从 `clean_dataset` 的
  返回值 `changes_summary.plan_steps` 里取,该字段由本仓库升为**稳定契约字段**
  (C3)。未来若真要加人工确认环节,再由本仓库提供 `execute_plan(plan_id/
  plan_path)`。
- **端口定案**:本仓库 HTTP 模式起在 **8001**(匹配 MAEDA `settings.py` 的默认
  值),rag-framework 起 8002,MAEDA 配置零改动。`CLAUDE.md` 里 HTTP 示例的
  8000 需同步改成 8001(待办,本次未改 CLAUDE.md)。
- **循环控制**:MAEDA 外层循环调用 `clean_dataset` 时 `max_rounds` 固定传 1,
  "最多 3 次"的清洗循环完全由 MAEDA 图层控制,避免内外两层循环叠加。

**同机部署假设(显式写出)**:`cleaned_path`、`plan_path` 都是本仓库写到磁盘、
MAEDA 直接按路径读取的文件——当前全部方案默认 MAEDA 与本仓库共享文件系统(同
机运行)。跨容器/跨主机部署之前,这条路径必须重新设计。

## 统一错误传播语义(C4,外部评审指出的阻塞项,此前三方都漏了)

本仓库的 `_error_response`(`mcp_server/mcp_app.py:85`)在工具内部出异常时返回
`{"error": true, "error_type", "message"}`,但因为它是**正常 return**,MCP 协议
层仍然是 `isError=false`。MAEDA 此前只对 RAG 做了 `error` 字段检查,对本仓库的
四个工具**没有做**。后果很具体:本仓库已经失败了,MAEDA 却把这个缺字段的响应
按正常 schema 解析,得到 `row_count=0, columns=[]`——看起来像"空数据集/不需要
清洗",于是流程照常往下走。这比直接崩掉更危险,因为它是静默的。

定案:

- **MAEDA 侧(M5)**:解析四个工具的返回值之前统一检查 `error` 字段,命中即抛
  `MCPToolError`,进入分级处理(strict/degraded 两档)并留痕。
- **本仓库侧(C4)**:不可恢复的执行失败尽可能改成**真正的 MCP tool error**;
  允许返回的业务失败要用稳定明确的状态字段,**不与成功响应混用**;
  `{"error": true}` 这个 envelope 在迁移期保留,由 MAEDA 的 M5 兜住。
- **TB2 增加演练**:四个工具各制造一次内部异常(例如喂一个不存在的文件路径),
  验证 MAEDA 把它识别为"服务可达但工具执行失败",而不是解析成空结果或正常响应。

## 要带进 MAEDA 讨论的 grill-me 决策

1. **定位**:这个项目就是 MAEDA 的清洗子系统,仅此而已。不再是独立的通用清洗
   器——正是这个"通用"框架让项目一度显得毫无意义。已放弃。

2. **Intent-driven 清洗**(要和 MAEDA 一起定的真正设计决策):本仓库的
   `get_cleaning_plan` 已经在 `mcp_app.py:216` 构建了一个 `intent` 字典——
   ```python
   intent = {"dataset_path": csv_path, "detected_issues": []}
   ```
   这是个占位符。计划是:MAEDA 应该把它解析出来的分析问题(比如"按地区看月度
   营收趋势")作为新增参数传给 `clean_dataset`,
   `agent/llm_planner.py::LLMPlanner` 据此把清洗范围收窄到下游分析真正会用到
   的列,而不是不分青红皂白地清洗全部列。这需要 MAEDA 那边做一个决定:在
   `~/MAEDA/src/graph/nodes.py`(大约 167-183 行,`clean_data` 节点)的哪个位置,
   解析后的 intent 才能被拿到并往下传?intent payload 的最终 schema 在 TB3 定。

   **深挖 `agent/llm_planner.py` 和 `mcp_server/tools/profiling.py` 后发现的修
   正:光靠 intent 解决不了真问题,只能缩小问题范围。** LLMPlanner 从来看不到
   原始数据——它只看画像报告(截断到 50 列,`llm_planner.py:399`),而这份报告
   本身就很单薄:`example_values` 字面意思就是 `.head(2)`
   (`profiling.py:301`,前两个非空值,不是随机采样),而且**完全没有分布统计**
   ——没有 min/max/mean/median/分位数,没有 value_counts。所以那些能归结为统计
   量的判断(`looks_numeric`、`null_ratio`、`pseudo_null_count` → coerce_types、
   handle_missing 的阈值、deduplicate)没问题,因为 profiler 已经在全量数据上
   算出了这个 flag,LLM 只是读它。但那些需要业务语义的判断——这个数值列是营收
   (极值是真实数据)还是 ID(极值是错误)?这个 null 是缺失值还是合法的"不适
   用"状态?"IT"/"it" 该不该大小写归一(是部门代码就不该动,是拼写错误就该
   动)?——完全没有统计信号可以依靠,于是系统提示词(`llm_planner.py:276-288`,
   规则 14)退化成一张**硬编码关键词表**:列名包含 `sls_`、`revenue`、
   `margin`、`discount` 的就跳过异常值裁剪,别的就是瞎猜。这张关键词表正是
   "clean_strings → coerce_types → ... → handle_outliers" 这条管线对"清洗必须
   基于真实业务场景"这句话给出的答案——业务语境感知没有被真正解决,而是石化
   成了一个 prompt 补丁。

   Intent 收窄范围能解决**广度**问题(不去碰分析用不到的那 40 列),但解决不了
   **深度**问题(在真正要用到的那 4 列上依然是在猜)。真正能补上这个缺口的做
   法是:一旦 intent 把列集从约 50 列收窄到约 4 列,就有 token 预算给这 4 列做
   一份**真正的画像**,而不是 `.head(2)`——省下原来花在 46 个无关列上的预算。
   这样规则 14 的关键词表就从"唯一可用的信号"变成 LLM 可以拿真实分布去交叉核
   对的东西,而且这是一块范围明确、可落地的工作(涉及 `profiling.py` 的逐列统
   计和 `llm_planner.py` 的 prompt 构建),跟上面 MAEDA 端的接线工作相互独立。

   **边界(外部评审后修正,本文件早先"完整 value_counts"的提法作废)**:方向
   对,但无边界不可取——高基数列有性能与 token 风险,客户名/邮箱/订单号这类列
   还会**泄露敏感值**。改为"预算受控、类型感知、默认脱敏":
   - 分类列:top-K + other count + 基数/集中度或熵,不做完整枚举
   - 数值列:min/max/mean/median/固定分位数/IQR
   - 日期列:起止/间隔分布/格式一致性
   - 文本列:长度分布/模式摘要/少量**脱敏**样本
   - 随机采样固定 seed,且有严格数量上限
   - **高基数或疑似标识符列禁止完整枚举**
   - 每列与每次请求都设行数/字节/token 预算
   - 画像输出要**记录截断信息**,让 planner 知道自己看到的是摘要而不是全量

3. **Scorecard/验收标准的变化**:`validate_quality` 不应再用一个抽象的"干净
   分"打分,而应该检查"分析意图需要的列是否真的可用"——这和决策 2 是一体的。
   **约束(联合议题 = TB4,已提前为阶段 2 首项)**:这会改变 `passed`/`score`
   的语义,而 MAEDA 清洗循环的触发即将依赖新增的 `has_critical_issues` 字段
   (同一套判分逻辑)——两者必须和 MAEDA 联合设计,不能单方面改。TB4 要一次定
   清楚这几件事,定完才动手:
   - **全表平均指标的稀释问题**:分析必需的营收列严重缺失,可能被大量干净列拉
     平均稀释掉;ID 列的极值未必是异常;与本次分析无关的脏列未必该触发清洗
   - 结构性问题与 intent-specific 可用性问题**如何组合**成一个判定
   - 哪些问题**触发自动清洗**、哪些**只产生 caveat**、哪些**必须人工确认**
   - **intent 缺失时的基线判定**是什么
   - 分工:`has_critical_issues` 只作清洗**前**触发条件,`validate_quality.passed`
     作清洗**后**退出条件

4. **可观测性**:`mcp_server/tools/generate_report.py` 目前是一个 MVP 级别的
   JSON 占位符(见它自己的 docstring)。计划是把它升级成每次运行都产出一份自
   包含的静态 HTML 报告(前后对比、逐步 diff、失败步骤高亮、scorecard)——这份
   报告将取代被删除的 Streamlit UI(`app_streamlit.py`,待删除),成为真正能看
   到一次运行做了什么的方式。目前还没做。

5. **范围裁剪**(清洗器仓库自己的事,和 MAEDA 无关):删掉
   `app_streamlit.py`;清空 `artifacts/runs/` 下约 982 个 debug 运行残骸
   (`debug_test*`、`case_test`、`large_test*` 等都是可丢弃的);归档
   `~/agentic-data-cleaner`(v1,已被本仓库取代)。

   **[外部评审后修正]这三件事是破坏性操作,必须拆成独立批次,不要和功能集成
   放在同一批次里做,也放在所有集成工作之后**:删 `app_streamlit.py` 之前先确
   认没有测试或文档依赖它,且要等静态 HTML 报告(决策 4)真正具备替代能力之
   后;v1 仓库**只归档不删除**。**清理不作为 TB2 或 intent-driven 开发的任何
   依赖**——不允许因为"还没清理完"阻塞集成进度。

6. **发布**:把本仓库推到 GitHub,从 MAEDA 的 README 架构图部分链接过来。简历
   上不单独列——并入 MAEDA 的叙事。

## 清洗器侧的架构评估(本仓库,不需要改 MAEDA)

检查了一下:既然本仓库现在的定位是 MAEDA 子系统,原有架构(两阶段管线:
profile → plan+execute,经 `agent/runner.py::run_two_stage` →
`agent/executor.py` → `mcp_server/client.py` 的
`MCPClient.TOOL_ALIASES` 分发)需不需要变。管线骨架是稳的,已确认是一条真实
贯通的单一代码路径,不是两套并行逻辑(`clean_dataset` 确实调用了
`run_two_stage`,不是抄了个近路)——这部分不需要重写。但有三处具体问题需要
修:

1. **`global_constraints` 被逐字复制了两份**,分别在 `mcp_app.py:217-228`
   (`get_cleaning_plan` 内部)和 `runner.py:286`(`run_two_stage` Stage 2 内
   部)。同一份 `min_confidence_by_tool` 字典,复制粘贴出来的。风险:如果
   MAEDA 先调 `get_cleaning_plan` 审阅一份计划,再调 `clean_dataset` 去执行它,
   未来只改了其中一份而漏改另一份,就会导致 MAEDA 审阅的计划和实际执行的计划
   是在不同的置信度阈值下生成的。修法:抽成一个两处都引用的共享常量。

2. **MAEDA 一次往返里数据集被 profile 了两次。** 结论不变,但**形态随定案更新
   了**:MAEDA 已定案不再调 `get_cleaning_plan`,所以现在的重复不是发生在
   `get_cleaning_plan` 与 `clean_dataset` 之间,而是发生在 **MAEDA 自己调的
   `profile_dataset` 与 `clean_dataset` 内部的 Stage 1**(`runner.py:245`)之
   间——同一份数据集被从头 profile 两遍。这不是正确性 bug,但在每一次 MAEDA 的
   分析请求上都是纯浪费的重复计算,数据集越大越明显。修法:让 `clean_dataset`
   能接收一份已经算好的画像引用(`profile_ref` 或 `run_id`),有就跳过 Stage 1
   的 profiling。

   **约束**:`profile_ref` 必须包含**数据文件指纹与画像版本**,由服务端校验后
   才允许复用——否则跨文件误用(拿 A 文件的画像去清洗 B 文件)或过期复用(文件
   已经变了还在用旧画像)都会静默产出错误结果,而这类 bug 极难在事后定位。

3. **在核查 intent 到底怎么流转时发现的 planner 模式分叉**:
   `agent/planner.py` 里基于规则的 `CleaningPlanner` 从头到尾只读
   `intent.detected_issues`(`planner.py:91,104`)——它完全没有"这次分析需要哪
   些列"这个概念,不重写代码永远不会有。`intent` 这份数据只有在
   `agent/llm_planner.py::LLMPlanner` 里才会真正送到 LLM 面前,被序列化进
   prompt(`llm_planner.py:341`)。**2026-08-12 已定案:MAEDA 集成固定使用
   `planner_mode="llm"`。** 规则 planner 继续作为不需要 API key 的
   CLI/离线默认模式保留(按 `CLAUDE.md`),但不在 MAEDA 这条路径的范围内——
   intent-driven 清洗、上面决策 2 里更深的逐列画像、以及下面的口径解释,都需要
   LLM 参与才能被理解,不存在一个能靠规则 planner 跑通的阉割版本。这意味着
   `ANTHROPIC_API_KEY` 这个要求(`.env` 里的 `PLANNER_MODE=llm`,按
   `CLAUDE.md`)对 MAEDA 集成来说是硬依赖,不是可选项——MAEDA 那边的环境必须
   先把它设好,下面"MCP 路径真的跑通"这条验收标准才有可能达成。

   **契约影响(补充)**:MAEDA 目前调用时根本不传 `planner_mode`,服务端默认走
   `rule`——所以"固定用 llm"对 MAEDA 是一项**新增接口要求**:MAEDA 调
   `clean_dataset` 时要显式传 `planner_mode="llm"`(经 Pydantic Settings 配置,
   不在调用点硬编码),本仓库环境需配好 `ANTHROPIC_API_KEY`。分阶段执行:连通
   性冒烟测试(TB0)先用 rule 模式排除 LLM 变量,intent-driven 路径再切 llm。

   **运行与降级契约(外部评审后新增)**:只规定"用 llm 模式 + 配 API key"是不
   够的,还要定清楚:
   - **运行参数**:provider / model / 超时 / 重试 / 速率限制
   - **输出校验**:LLM 返回的 plan 必须过 schema 校验;非法 plan、未知工具、未
     知列、越权参数**必须拒绝执行**(本仓库已有 `validate_plan` 的
     `AVAILABLE_TOOLS` 白名单和 executor 的 confidence gate,补齐缺口即可,不
     需要另起炉灶)
   - **降级安全默认值**:LLM 失败后**可以**生成 rule 计划用于诊断或展示,但
     **不得在没有明确状态字段与日志标记的情况下,自动降级执行修改性步骤**——
     否则 MAEDA 会以为跑的是 intent-driven 清洗,实际跑的是关键词表瞎猜版
   - **评测可复现性**:评测时如何固定 model、参数与随机性

## 待优化模块:CSV/TSV 表头/分隔符/编码识别(纯本仓库内部问题,和 MAEDA/RAG 无关)

这一节和另外两个项目没有任何关系,记在这里只是因为这份文件是当前最新的架构
盘点记录。

**先核查了一遍是不是只有 CSV 有这个问题——不是,结论按格式列清楚:**

| 格式 | 表头/列名识别情况 |
|---|---|
| CSV | 不准,裸调用,无任何加固。 |
| TSV | **同样不准。** `read_tsv`(`_utils.py:66-68`)就是 `pd.read_csv(dataset_path, sep="\t")`,和 CSV 是一模一样的裸调用,虽然在 `_READERS` 里有专门的处理函数,内部完全没做加固。 |
| Excel(.xlsx/.xls) | 有真实机制(`_detect_header_row`,见下),但不是绝对精准——它是单信号打分("非空字符串单元格最多的一行"),遇到数字型表头(如年份列名)或长文本的合并单元格备注行,可能打分更高导致误判。 |
| JSON/JSONL | 不属于同一类问题——没有"表头行"概念,列名直接来自 JSON key,不存在"认错哪一行是标题"的风险。风险点不同(嵌套展平成 `parent.child`、多个 list-valued key 时只取第一个匹配的),不在本节讨论范围内。 |
| Parquet | **天然免疫。** 列式格式,schema 内嵌在文件元数据里,读取时列名直接来自文件本身,不存在"猜哪行是表头"这回事。 |

所以这个模块准确的范围是 **CSV + TSV**,不是只有 CSV。

**现状**:`_utils.py:25-26` 的 `read_csv` 是裸调用——
```python
def read_csv(dataset_path: str) -> pd.DataFrame:
    return pd.read_csv(dataset_path)
```
没有 `header=`、`sep=`、`encoding=`,表头永远默认是第 0 行。`read_tsv`
(`_utils.py:66-68`)是同款裸调用,只是多传了 `sep="\t"`。对比之下,Excel 路
径的 `_detect_header_row`(`_utils.py:29-46`)是真正做了工作的:扫前 20
行,给每行的非空字符串单元格数打分,取分数最高的一行当表头。但 `_READERS`
字典(`_utils.py:101-110`)里没有 `.csv` 条目,`ingest_dataset`
(`_utils.py:113-123`)对 `.csv` 的处理就是原路径直接返回、完全不碰;`.tsv`
虽然在 `_READERS` 里,走的是 `read_tsv`,但那个函数本身没加固。后续
`profiling.py:143`、`mcp_app.py:133/357/361` 里所有 `pd.read_csv()` 都是这
个未加固的裸调用。

**为什么这个问题必须精准解决,优先级不比今天聊的其他问题低**:它是整条管线
最上游的单点故障。如果真实表头不在第 0 行(报表导出常见的"标题行+空行+表
头"结构),`pd.read_csv` 会把标题行当数据、把第一行数据当列名——不会报错,
是**静默产出错误结果**。列名一旦认错,intent-driven 设计里 MAEDA 传来的业
务列名(`revenue`、`order_date`)在 profiling report 里根本对不上号,LLM
planner 从地基上就是错的。这比 `.head(2)` 采样不够随机更严重——那个是清洗
决策不够精确,这个是列本身认错。

**计划(尚未实现)**,复用 `_detect_header_row` 已验证的打分思路,但要针对
CSV/TSV 场景加固到"精准"这个要求,顺带把 Excel 那版单信号打分也一并加固
(见第 1 点):

1. **表头行探测**:用 `pd.read_csv(dataset_path, header=None, nrows=20)`
   读裸行(TSV 同理传 `sep="\t"`),对每行打分。只用"非空字符串单元格数
   量"这一个信号不够精确——全分类列的数据集,数据行本身字符串也很多,容
   易和表头混淆(这也是 Excel 那版 `_detect_header_row` 目前唯一信号的弱
   点)。需要三个信号组合判断:该行是否几乎全是**唯一**非空字符串(表头名
   不该重复、不该为空);该行的非空单元格数(列数)是否和后续多数行的众数
   列数一致(排除混进来的说明行、分隔符数不对的干扰行);这两个信号叠加基
   础的字符串占比信号。这套加固后的打分函数应该同时替换掉 Excel 路径里的
   单信号版本,而不是只给 CSV/TSV 单独写一份——三种格式共用同一个更精确的
   打分逻辑。
2. **分隔符探测**(CSV/TSV 专属,Excel 不需要):CSV 不一定是逗号分隔——欧
   洲区域设置常用分号,也有系统把 TSV 存成 `.csv` 后缀。用
   `csv.Sniffer().sniff()` 探测,或者直接给 `pd.read_csv` 传
   `sep=None, engine="python"`(pandas 内置走 Sniffer)。
3. **编码探测**(CSV/TSV 专属):优先 `encoding="utf-8-sig"`(正确处理 BOM,
   没有 BOM 时行为等同普通 utf-8,无副作用);捕获 `UnicodeDecodeError` 后
   退到 `chardet`/`charset-normalizer` 探测或 `latin-1` 兜底。
4. 三步封装成一个 `read_delimited_robust()`,`.csv`/`.tsv`/`.tab` 都走这条
   路径,给它们在 `ingest_dataset` 里加一条独立处理路径,而不是让 `.csv`
   继续"pass through"、让 `.tsv` 继续走没加固的 `read_tsv`——探测表头/分隔
   符/编码和"格式转换"是两码事,不该因为不需要转换格式就跳过这一层。

**外部评审后的补充要求**:三信号表头识别方向对,但 `csv.Sniffer` 和启发式打分
都**不保证准确**,而这里最危险的失败模式不是"探测失败",是**静默采用了错误的
表头/分隔符/编码**。所以上面四步之外还要有:

5. **显式覆盖参数**:`delimiter` / `header_row` / `encoding` 允许调用方直接指
   定,绕过探测——探测是兜底,不是唯一入口。
6. **置信度与证据**:探测结果要带一个置信度和判定依据;**低置信度时返回
   `needs_review` 而不是静默猜一个**,把决定权交回上层。
7. **结构健全性检查**:列数稳定性、重复列名、空列名、异常行比例。
8. **编码**:固定 fallback 顺序(`utf-8-sig` → 探测 → `latin-1`),并**记录最终
   实际采用的编码**,不要让它成为一个不可见的隐式决定。
9. **CSV/TSV/Excel 共用同一套表头评分逻辑**,不给 CSV/TSV 单写一份(否则三种格
   式会各自漂移)。
10. **canonical loader**:profiling、validation、行数计算全部走同一个读取入口,
    把剩下那些散落的裸 `pd.read_csv()`(`profiling.py:143`、
    `mcp_app.py:133/357/361`)全部消灭——只有单一入口,加固才有意义。

## 清洗影响指标必须 diff 化(外部评审新增,已对代码核实)

`mcp_app.py:365` 目前是:

```python
rows_affected = abs(original_rows - cleaned_rows)
```

这只是**行数差的绝对值**。单元格修改、类型转换、日期标准化、大小写清理——这四
类清洗操作**一行都不增删**,所以哪怕改了一大片数据,这个值仍然可能是 0。也就是
说本仓库当前对外报告的"清洗影响"在最常见的清洗场景下是失真的。

定案:

- 现有字段改名为 `rows_added_or_removed`(名副其实),或直接基于 diff 计算真实
  变更量
- 完整响应分别报告:`rows_removed` / `rows_added` / `rows_modified` /
  `cells_changed` / `columns_changed`
- **这项必须在端到端 A/B 评测(阶段 4)之前完成**——MAEDA 的 D4"有无 cleaner
  的对照演示"是整件事的面试演示核心,而它的可信度直接建立在这个指标上。用一个
  测不出单元格修改的指标去证明"清洗有用",演示本身就站不住。

### 落地结果(ECOSYSTEM_INTEGRATION_PLAN.md 附录 CG.4 裁定 → 附录 CS 实现)

**改名方案被否决**:`rows_affected` 是跨进程契约字段(MAEDA 侧
`src/mcp_client/models.py:200` 声明为必填),改名或就地改义都属于"同版本号下静默
改语义",违反硬约束 7。采用的是**新增字段、`rows_affected` 语义一动不动**:

- `clean_dataset` 响应新增顶层 `impact`:`rows_added` / `rows_removed` /
  `rows_modified` / `cells_changed` / `columns_changed` / `columns_changed_names` /
  `columns_added` / `columns_removed` / `steps_with_diff` / `aggregation` /
  `rounds_counted` / `total_rounds`;
- `executed_steps[].rows_affected` 不再硬编码 `0`,取该步 diff 的行数差(与顶层
  同一定义);同项新增 `executed_steps[].impact`;
- `execution_plan.steps[].impact` 加法扩展出 `rows_added` 与列级变更(U.11:加法
  不升版本号)。

**读这些数时必须知道的三条**(均在 `mcp_app.py::_impact_from_diff` /
`_aggregate_impact` 的 docstring 里):

1. `aggregation="sum_over_steps"`——同一个单元格被两步改到会计两次,它回答的是
   "做了多少清洗工作",不是"与输入的净距离";
2. ~~删行步骤(`deduplicate`/离群丢弃)的 `rows_modified`/`cells_changed` **偏高**~~
   **已修复(附录 CT.7 / 清单 (13),2026-08-22)**:`_build_changes` 不再按 DataFrame
   index 对齐。删行工具(`deduplicate` / `handle_missing` 的填后去重 / `handle_outliers`
   的 `action="remove"`)现在把"每条幸存行原本是输入文件的第几行"显式交给
   `generate_diff`;未声明时,行数不变按位置对齐,行数变化按内容对齐。
   `changes.row_alignment`(`declared`/`positional`/`content`)记录本次用的是哪种,
   `changes.rows_compared` 记录参与逐格比较的行数。**`rows_removed`/`rows_added`
   的定义未动**(仍是行数差),此前也一直是准确的;
3. `rounds_counted < total_rounds` 表示这些数只覆盖最后一轮(manifest 只指向最后
   一轮的 stage-2 run log)。

## 多轮清洗的停止与防振荡规则(与 MAEDA 的 M7 回环联动)

"最多三轮"只是上限,不是停止条件。光有上限会出现两种坏情况:明明第一轮就干净
了还空转到第三轮;或者反复在同一列上来回改、越改越差直到撞上限。所以除上限外
还要定:

- **validation 通过立即停止**,不跑满轮次
- **本轮无实际 diff 即停止**(没有变化就不会有下一轮的变化)
- **分数无改善或变差时停止,并标记 `needs_review`**——退化必须暴露出来,不能
  当成正常结束
- **同一操作不得无变化地重复作用于同一列**(防振荡)
- **每轮留痕**:输入文件指纹、plan、执行步骤、diff、验证结果
- 返回明确的 **`stop_reason`**,让 MAEDA 的 decision trace 能解释"为什么停在这
  一轮"

这套规则和 MAEDA 的 M7(清洗回环重写)是一体的,在 TB4 一起定,两边不能各定各的。

## 跨项目事项:把口径解释提到清洗之前(MAEDA + RAG,不是本仓库的事)

这件事**不属于** `agentic-data-cleaner-v2`——清洗器没有业务知识来源可用,也不
应该长出一个来。它属于 `~/MAEDA`,数据来自 `~/rag-framework`
(RAG-MCP-Server)。之所以记在这里,是因为它直接解释了上面提到的"深度问题",
也因为这份 handoff 是三个项目共用的文档。

**发现**:在 `~/MAEDA/src/graph/builder.py:78-79` 里,边的顺序是
`generate_viz → retrieve_domain_knowledge → generate_insights`。领域知识
(经 RAG-MCP-Server 检索的口径/业务定义)目前只在流程末尾被引入,用来给最终的
叙述文本调味。它从未到达 `clean_data` 节点(`nodes.py:167-183`)——而这个节点
运行在 `plan_analysis` *之前*,也就是说清洗发生时,任何领域知识都还不存在。

**这造成的缺口**:LLMPlanner 靠关键词表瞎猜的那些问题(营收列还是 ID 列、有意
义的 null 还是缺失的 null、部门代码式大小写还是拼写错误——见上面决策 2)恰好
正是一份业务词表/口径定义能够直接回答的问题,而不必靠猜列名的子串来推断。如
果 MAEDA 能在调用 `clean_dataset` *之前*,先把分析意图相关列的口径解析出来,
这份语境就可以顺着清洗器已经在接收的同一个 `intent` 载荷传过去(见决策 2)——
清洗器这边不需要新增任何管线,只是 intent 对象变得更丰富了。intent 的最终结构
在 TB3 定。

**修复方案的大致形状(审核后修正,细节该在 MAEDA + RAG 那两个会话里设计)**:
清洗需要的这些内容(列语义、null 语义、大小写是不是部门代码)属于 rag 文档定
义的**策展层**辖区,按其推论一不该走 RAG 检索。所以解法不是"把领域知识查询
(RAG 检索)提前",而是 MAEDA 把口径词表的按-schema-过滤结果注入第 [2] 步的
intent payload,顺着清洗器已经在接收的同一个 `intent` 参数传进来。清洗器侧结
论不变——intent 对象变丰富,不需要新增任何管线。注入逻辑具体怎么落在 MAEDA
的图上,是 MAEDA 的设计决策,不该从清洗器这边替它拍板。

## 需要补的测试(C5 + 阶段 3 补充)

现有 284 个测试覆盖的是各个清洗工具本身,契约层和健壮性几乎没有覆盖——这正是
这轮所有错配能一路潜伏到今天的原因。要补的:

**契约层(C5,阶段 1)**
- 四个工具的成功响应 schema 测试
- 四个工具的**内部错误传播**测试(对应 C4:失败时 MAEDA 必须能识别为失败)
- 脏数据触发清洗 / 干净数据不触发
- 重复清洗的**幂等性**

**健壮性与语义(阶段 3)**
- LLM 返回非法计划时**不得执行**
- intent 引用不存在的列 / 重名列 / 大小写不匹配的列时的行为
- CSV/TSV/Excel 的**表头 × 分隔符 × 编码矩阵**
- 低置信度读取进入 `needs_review`(而不是静默猜测)
- diff 与清洗影响指标的正确性
- 多轮停止的四种条件各测一次:通过 / 无变化 / 退化 / 达上限
- `run_id`/`profile_ref` **不得跨数据文件错误复用**

## 验收标准(怎么判断这事真的修好了)

- MAEDA 至少完整跑通一次真实的 MCP 路径;`~/MAEDA/README.md` 里"0% exercised"
  那句话被替换成一句真话。
- 一个可复现的演示:同一份脏数据 + 同一个分析问题,没接清洗器时分析结果错误
  /失败,接上之后结果正确。这就是面试演示——也是这整件事的意义所在。
- 每次运行都留下一份双击即可打开的静态 HTML 报告。

## 下次打开 MAEDA 会话时从哪里开始

先读 `~/MAEDA/src/graph/nodes.py` 里 `clean_data` 节点附近(约 160-190 行)和
`~/MAEDA/src/mcp_client/fallback.py`,看清楚 fallback 具体在哪个位置、怎么触
发的,然后:

1. 端口已定案(见"已达成的契约决定"):本仓库起在 8001,MAEDA 配置零改动,
   不需要动 `DATA_CLEANER_MCP_URL`。
2. 启动本仓库的服务:
   `python -m mcp_server.mcp_app --transport http --port 8001`
   (在 `~/agentic-data-cleaner-v2` 目录下执行)。
3. 用一份脏数据跑一次 MAEDA,确认 MCP 调用日志里出现的是 `mode="mcp"`,不是
   `"fallback"`。
4. 在 MAEDA 调用本仓库会用到的那个 `.env` 里设好 `PLANNER_MODE=llm` 和
   `ANTHROPIC_API_KEY`——按上面的架构评估,MAEDA 这条路径只能走 LLM planner,
   所以这一步是第 5 步的前提,不是可选项。
5. 只有前面都跑通了,才去处理 intent 传递的设计(决策 2)——包括更深入的画像
   方案和口径解释的时机问题,这需要跟当时打开的 MAEDA 或 RAG 会话一起定。顺
   手把 `global_constraints` 去重、把两次 profiling 的调用合并(架构评估第
   1、2 点)——反正都在 `get_cleaning_plan`/`clean_dataset` 这两条代码路径上,
   这次工作本来就会碰到它们。
