# 02B r1 · 从签收底座只读核验

在论文12仓库根目录、`p12/tasr-02b` 分支、原 Windows x64 环境执行下行。强制 `-B -X utf8` 且开启断言。验收读已封存的动态库，**无需重新编译、安装依赖或重新跑正式求解**。

~~~powershell
& 'python' -B -X utf8 'stage2_method\reproducibility\verify_stage2b.py'
$LASTEXITCODE
~~~

返回 0 表示本快照的技术复核通过。它不会改变人工验收状态。读取单例时只会调用冻结的 load_dev。整个核验不执行原版 00B、01 或 02A 验收入口，不打开外部工单。原版 00B 仅使用本轮单次人工许可的 [退出码](../validation/logs/upstream_exit.json)，不得据此重复调用。样例测试会从阶段一的验证模块导入合成构造与穷举函数，不调用其主程。

## 核验链

1. [环境锁](environment.json)、[运行依赖](requirements.txt) 及 `-B`、版本、标签、冻结来源指纹。工作区仓库零字节码缓存。核对 P1_r1、P2A_r1 与所有冻结指针。两个阶段的文档不做硬编码摘要比对。
2. [release.py](release.py) 重算全部 Tier-1 文件、目录集合、原始封存根及短摘要，检查 Windows 只读位。[memory/02](../../memory/02_method_and_falsification.md) 与 [PROJECT_STATE](../../PROJECT_STATE.md) 绑定 manifest 自身。Tier-2 说明按修订与 Git 版本管理。交付表由原记录重新生成并逐字节核对。
3. [archive_check.py](archive_check.py) 仅作静态校验。遍历 P2A_r1 的已封存资产与旧备选索引，验证所有文件及 seal，不执行旧实验。上游未打开新比较，也不重算旧名次。
4. 独立进程重跑封版 [微例](../implementation/soundness_test.py)、[SL3-Cpp](../experiments/baselines/port_test.py)、[适配器](../experiments/baselines/test_adapter.py)、[符号枚举](../theory/symbolic.py)、[各域最优差距](../theory/micro_cases.py)、[负控](controls.py)、[合成压力](../validation/stress.py) 和 [功效](../validation/power.py)。用对应完整日志核对，比较前只归一化秒数或剩余秒数，不忽略计数、全序、状态和负控结果。
5. [audit_runs.py](audit_runs.py) 从预登记与实际分配重建每一个预期冷跑键，检查时间戳无重叠、CPU、资源、成员、编号、签名与密封。对每个非重复字节的真实输出，原始 [judge.py](../experiments/judge.py) 已调用冻结的 RunRecord.scored。严格重放所有同字节重绑的见证和本格回执。复验逐格再用整表原生引擎重建，比较标号原量、所有刻度、各界编辑、零流成本和各期利用率。另按 Python 有理模型重新核对刻度、逐标号删边割、锁和 [物理 MCF](references.py) 的路径与对偶。没有将启发式轨迹当作下界。复验不为每个解重新跑一遍原有高成本的全表 Python 转发。
6. [report.py](../experiments/report.py) 重新合成全部配对、两套包络、动因指标、轨迹曲线、三开关交互、原始表和五道守卫判决。[accounting.py](accounting.py) 核 CPU 总账。主阶段止于人工验收。

## 复验器调试记录

首次全量核验在 Tune 的 setA-05、SL1、10 秒、编号 0 出现证书断言失败。发布 DLL 的 make_net 只保留当前一个网络。复验器先建标号下界再调用物理 MCF 核验，后者新建 Engine，覆盖了原生下界。在同一已封存见证上，调用前原生锁数为 1，调用后为 0，保存值与独立有理证书均为 1。现在先核验物理下界，后建证书上下文，再遍历该例见证。独立标号集合及锁数的等式均未放宽。原求解进程每格只有一个上下文，原始数据、求解器、评分、预登记及判决未改。此前离线生成汇总时也曾补齐 references.py 的本地模块路径，作用仅为直接启动报告脚本时可导入已锁定内核。

## 环境与还原

- 解释器路径及版本见环境锁。解释器、数据挂载、单核亲和性、完整 Git 对象和标签属于本机复核前提。只读账本使用固定 venv 的 psutil、SciPy、NumPy、HiGHS、OR-Tools、SymPy 与 Numba。底层库环境变量强制单线程。环境锁保留实际平台报告的 Windows 字符串和 CPU 名称。原始观测的硬件由每格 environment.json 证明。
- Git 不运输 Windows 的只读属性。迁移副本需先从可信提交恢复上游各阶段原有封存属性。对本包可先运行下列第一行，比对两处真实指针和可信 Git 快照。确认文件及所有哈希一致后，第二行只恢复该副本本包现有文件的只读属性，**它是单独的迁移步骤**。常规验收只需页面顶部的一条命令。
- 发现文件或记录不符应回到原始受信提交恢复。禁止用重新生成摘要、覆盖原实验或换同名文件消除报错。

~~~powershell
& 'python' -B -X utf8 'stage2_method\reproducibility\release.py' --hash-only
& 'python' -B -X utf8 'stage2_method\reproducibility\release.py' --protect
~~~

## 构建与冷跑说明

[build.py](build.py) 指向隔离 Zig 0.13.0 的 `TASR_ZIG_HOME\ziglang\zig.exe`，使用短 ASCII 缓存路径。试验与发布分别从 development 和 implementation/native 的 api.cpp 编译。两端均用 `c++ -std=c++20 -O3 -DNDEBUG -fno-rtti -s -shared -DSEARCH`，构建进程固定核 6。首次沙箱编译失败，后续获准使用本机现有工具链构建。重新构建仅适用于独立空目标副本，目标 DLL 文件用独占方式创建。构建产物的身份以已封存文件为准，不能假定跨编译器或缓存的逐字节复现。以下构建示例不属于验收命令。

~~~powershell
& 'python' -B -X utf8 'stage2_method\reproducibility\build.py' --release
~~~

**历史执行顺序。** [预登记](../preregister.json) 固定后，先试验配置两路端口与两项开发变化。封版锁定后，先运行 2B-Tune 的 main、heavy、repeat、repeat300，再由 judge 同批独立判决。资源模型给出 [整组追加范围](../validation/repeat_allocation.json)。最后才登记 [内部复用批次](../validation/indep_val_usage.json)，冻结后运行并只反馈一次结论。实际完整命令可由 `stage2_method/experiments/supervise.py 阶段名 tune或sel`、`stage2_method/experiments/judge.py 阶段列表 tune或sel` 与 [design.schedule](../experiments/design.py) 展开，均用上述解释器和标志。原始单格保留完整代码与数据指纹、构建版本、实际时限、三个输入、退出和监督状态。原始目录已经封存，二次调用既不受本轮授权，也不能重写或替换记录。CSV 表与曲线可以在原始证据上**只读**重建核对，编号不代表独立新数据。

**统计和时间重放范围。** 只读复验每个 Dev 实例再经 load_dev 打开一次作为完整性核对，不产生新的调参或版本选择反馈。重复编号、新旧语言轨、两种臂和合成用例均不得混作独立检验单位。复验打印的是当前技术校验进程的 CPU，另有子进程开销。本轮预算按逐格实账加预留方式报告。[计算账](../experiments/results/compute.csv) 的 allowance 行没有冒充实测。
