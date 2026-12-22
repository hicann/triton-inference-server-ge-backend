# README

简体中文 | [English](./README_en.md)

## 新版本特性 v2.4.0

1. 支持直接加载 **OM 离线模型**：ATC 编译好的 `.om` 文件无需再经 GE 在线编译，省去首轮建图时间，大模型启动明显加快。
2. **OM 动态 batch 档位**：编译时用 `--dynamic_batch_size` 开好档位后，运行期按请求的实际 batch 自动选择档位执行。
3. **多输入 OM**：一个 OM 可包含多个输入，均可正常参与计算。
4. **OM 加载期严格校验**：遇到不支持的数据类型、H/W 动态档位、动态维不在 0 轴等情况直接报错并说明原因，不会带着错误元信息继续初始化。
5. 配置解析错误不再被吞掉：`config.pbtxt` 中的非法 `data_type` 等会立即报错退出，不再静默降级（issue #89）。

* 在AscendHub下载镜像时需确认好版本，若使用旧版本镜像，需要手工下载源码编译生成新的backend后才能支持新特性。

## 版本特性 v2.3.0

1. 支持对全局、session、graph 的options进行添加，从而进一步调优模型，相关案例请参考 [性能调优方法论](#性能调优方法论)。
2. 支持采用分档模式将符合条件模型转化为静态图，提高吞吐性能。
3. 补充如何采用分档模式+锁核+调整精度，进一步提高性能。

* 在AscendHub下载镜像时需确认好版本，若使用旧版本镜像，需要手工下载源码编译生成新的backend后才能支持新特性。

## 版本特性 v2.2.0

1. 支持从onnx文件读取模型输入输出信息, config中若无指定input，output，将会自动从文件中读取；
2. 调整动态图在多实例下使用多Session方式，提高并发吞吐(显存占用会增高)；
3. 支持动态batch场景小batch动态合并特性，配合多Session，提高吞吐；
4. 补充调优方法论以及cnclip模型的最佳实践；
5. 支持多模型特性，可支持同时拉起多个模型，提高显存利用率；
6. 支持非0轴动态shape场景；
7. 支持TensorFlow的pb文件。

## 介绍

ge-backend基于triton inference server框架实现对接NPU生态，快速实现传统CV\NLP模型的服务化。
triton inference server相关介绍请参考：
<https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html>

### 实现原理

triton inference server 提供了Custom backend 接口，允许通过自定义backend实现NPU设备接入。

1. 将本工程编译的backend文件libtriton_npu_ge.so安装到 {Triton-server源码安装目录}/backends/npu_ge/,  启动triton-inference-server服务端, server在拉起模型过程中根据模型设置，选择npu_ge后端对推理请求进行分发。
2. ge_backend 采用 GE组图方式进行推理，基于C++实现，支持GE的图优化、UB融合、多流并行等诸多特性，以便更好的为服务化模型提供更高吞吐。
3. 模型在使用该框架时需要转换为 ONNX 格式、TensorFlow 冻结图（`.pb`）或 ATC 编译的离线模型（`.om`），并基于 triton-inference-server 规范配置模型相关 config 以及版本信息。TensorFlow 模型需在 config 中显式配置输入和输出。OM 的输入输出信息由 backend 从模型描述符读取，config 中的 `dims` 需写成含 batch 的完整形状（见下方说明）。

### 特性支持情况

|  特性名称 | 介绍 |支持情况 |
|  ------  | ------   |------   |
|  多模型 |可支持一个server启动多个模型| √ |
|  多实例 |模型可同时处理多个请求，此特性需搭配多流并行或多卡使用| √ |
|  多卡支持 |一个模型可同时跑在多张卡上，每张卡可配置>1 的实例| √ |
|  多卡负载均衡|多卡情况下能根据每张卡上任务数量动态分配请求 | 目前仅支持所有请求shape一致场景  |
|  动态batch|支持input、output 的0轴为可变场景| √ |
|  GE静态图 |通过shape固定，实现初始化图时分配好所有显存，提高图执行效率| √ |
|  多流并行 |多实例场景下NPU支持多Stream，提高NPU利用率| √ |
|  锁核 |配置每一条stream使用Cube以及Vector核心数量，以便多stream情况下提高吞吐| √ |
|  非0轴动态 |支持非0轴情况下的动态shape| √ * |
|  自动配置 | 支持onnx模型自动读取input、output免配置| √ |
|  输出形状执行期解析 | 输出某维只能在图执行后确定（NonZero、CTC解码、Unique等）时，从NPU真实输出解析形状与字节数 | √ ** |
|  OM 离线模型 | 直接加载 ATC 编译产物，跳过 GE 在线编译，启动更快 | √ *** |
|  OM 动态 batch | OM 编译时开多档 batch，运行期按实际 batch 选择档位执行 | √ *** |
|  OM 多输入 | 一个 OM 可包含多个输入 | √ |

* 若output中包含动态轴，建议在导出onnx时指定其与input中轴的关系，详情请查看 [Torch模型转换为onnx](docs/zh/quick_start.md#执行推理)
** 若output中的动态轴既不在input中出现、也无法由input计算得出（如非零元素个数、解码时间步），无需强行给出具体值：config 中该维写 `-1`（或整个条目只写 `name`/`data_type`）即可，backend 会在执行后按真实输出解析。同一请求内该输出各样本形状需一致，不同请求之间可以不同。
*** OM 使用要点与限制：① 形状在 ATC 转换期固定，config 用 `max_batch_size: 0` 并把 batch 一起写进 `dims`（如 `[1,4]`）；② 开动态 batch 档位时 config 改用 `max_batch_size: N`，请求 batch 必须命中编译档位（如 1/4/8），不命中会明确报错；③ 暂不支持 H/W 动态档位和动态维不在 0 轴的情况，加载期会直接拒绝并在日志中说明原因；④ OM 与 SoC 型号、CANN 版本绑定，换卡或升级 CANN 后需重新转换。

## 快速入门

用户可参考 [快速入门](docs/zh/quick_start.md) 文档，从0-1掌握如何使用该backend快速接入NPU，实现小模型服务化。

### 编译依赖版本

编译需要 **CANN toolkit**、**onnxruntime 1.23.2**（官方 C++ 发行包，含 `include/` 与 `lib/`）以及已安装的 **Triton Inference Server**。onnxruntime 的头文件与动态库必须同版本，用更低版本（如 1.12）的头文件会因缺少 `Session::GetInputNames()`、无参 `GetSymbolicDimensions()` 而编译失败；也不要拿 `pip` wheel 里的 `libonnxruntime.so` 去配另一版本的头文件。完整要求与安装方式见 [编译环境要求](docs/zh/quick_start.md#编译环境要求)。

## 问题定位&工具

在服务启动、推理过程中遇到问题，可参考[问题定位](docs/zh/troubleshooting.md) 文档，定位具体问题

## 性能调优方法论

用户可参考此文档逐步提高模型吞吐，将性能调整至最优，文章最后以cnclip模型迁移为例，展示模型从转换至接入、运行、调优全流程，请点击 [性能调优方法论](docs/zh/performance_tuning_methodology.md) 查看

## 相关信息

* [贡献指南](CONTRIBUTING.md)
* [许可证](LICENSE)
* [所属SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ge)

## 联系我们

本项目功能和文档正在持续更新和完善中，建议您关注最新版本。

* **问题反馈**：通过GitCode[【Issues】](https://gitcode.com/cann/triton-inference-server-ge-backend/issues)提交问题。
* **社区互动**：通过GitCode[【讨论】](https://gitcode.com/cann/triton-inference-server-ge-backend/discussions)参与交流。
* **微信交流群**：通过添加【GE小助手】，并反馈需要加入【triton-ge-backend交流群】，小助手会将您添加至相应交流群：
![](docs/zh/figures/geas.jpg)
