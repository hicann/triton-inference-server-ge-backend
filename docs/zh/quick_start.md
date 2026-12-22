# 快速开始

本文档通过实例，展示模型文件制作、服务启动、尝试推理、性能测试整个流程，帮助用户快速熟悉、使用本插件。

## 环境准备

若使用910B或310P，可以直接在AscendHub获取相关容器运行，其余型号可根据以下教程制作。

### AscendHub 镜像获取

登录昇腾镜像仓库 <https://www.hiascend.com/developer/ascendhub>

搜索 "triton-inference-server-ge-backend"

根据昇腾卡片信息选择相应的镜像版本(目前仅上传910B、310P基于cann8.3.rc1的版本，其余版本需要用户自行生成镜像)

### 自制镜像

项目中提供了910B的镜像制作文件，可参考项目中的'Dockerfile' 进行创建。若使用不同型号、不同版本cann，需自行更换初始镜像。

### 进入容器

执行以下命令进入容器：

```bash
docker run -itd --privileged --name=triton_npu --net=host --shm-size=500g \

    --device /dev/davinci1 \

    --device /dev/davinci_manager \

    --device /dev/devmm_svm \

    --device /dev/hisi_hdc \

    -v /usr/local/dcmi:/usr/local/dcmi \

    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \

    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \

    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \

    -v /etc/ascend_install.info:/etc/ascend_install.info \

    -v /data/:/data/ \

    -v /home/:/home/ \

    -it {镜像名称} bash



docker exec -it triton_npu bash

```

## 编译 ge backend

若使用AscendHub镜像，相关二进制已放在/opt/tritonserver 相关目录下，无需二次编译。

若自行编译，需参考Dockerfile进行环境配置后，执行以下指令进行编译：

```bash
git clone https://gitcode.com/cann/triton-inference-server-ge-backend.git

cd triton-inference-server-ge-backend

bash build.sh

```

执行完成后，会在 `TRITON_HOME_PATH`（默认 `/opt/tritonserver`）的 backends 目录下创建 npu_ge 文件夹以及相关的 .so 文件

### 编译环境要求

编译前请确保以下依赖已正确安装并配置好环境变量：

| 依赖 | 安装路径 | 说明 |

| --- | --- | --- |

| CANN toolkit | `/usr/local/Ascend/ascend-toolkit/latest` | 编译前需执行 `source set_env.sh` |

| onnxruntime | `/opt/onnxruntime` | **版本 1.23.2**，须使用官方 C++ 发行包（`onnxruntime-linux-x64-1.23.2.tgz` / `onnxruntime-linux-aarch64-1.23.2.tgz`，含 `include/` 与 `lib/`）。详见下方说明。 |

| Triton Inference Server | `$TRITON_HOME_PATH`（如 `/opt/tritonserver`） | 需已安装，编译产物会放入其 `backends/` 目录 |

| Python3 + torch | — | `build.sh` 通过 `torch.compiled_with_cxx11_abi()` 自动判断 CXX11 ABI；torch 缺失或探测失败时打印 WARNING 并回退为 `USE_CXX11_ABI=OFF`，不会中止编译 |

<font color="#dd0000"> 注意：</font> onnxruntime 的**头文件与动态库必须来自同一个发布版本**，且版本不得低于 1.23.2 系列。实测用 ORT 1.12 的头文件编译会失败（该版本没有 `Session::GetInputNames()` 与无参的 `GetSymbolicDimensions()`）：

```text
error: no matching function for call to 'Ort::Unowned<Ort::TensorTypeAndShapeInfo>::GetSymbolicDimensions()'

error: 'struct Ort::Session' has no member named 'GetInputNames'

error: 'struct Ort::Session' has no member named 'GetOutputNames'

```

也不要只从 `pip download onnxruntime` 的 wheel 里取 `libonnxruntime.so` 去配别处的头文件——wheel 内不含 C++ 头，头库版本错配同样会编译失败或运行期行为异常。正确做法是按 `Dockerfile` 的方式下载官方 C++ 发行包解压到 `/opt/onnxruntime`，并把 `/opt/onnxruntime/lib` 加入 `LD_LIBRARY_PATH`。

### 编译参数说明

`build.sh` 支持以下参数，可通过 `bash build.sh --help` 查看：

| 参数 | 默认值 | 说明 |

| --- | --- | --- |

| `--build-type <类型>` | `Release` | 构建类型，可选 `Release` 或 `Debug` |

| `--incremental` | 关闭（全量构建） | 增量编译；默认会先清空 `build/` 目录 |

| `--tritonserver-version <版本号>` | `r24.02` | Triton Inference Server 版本号，同时作为 common / core / backend 仓库的 git tag |

| `--tritonserver-home-path <路径>` | `/opt/tritonserver` | Triton 安装路径；也可通过环境变量 `TRITON_HOME_PATH` 指定 |

| `--onnxruntime-path <路径>` | `/opt/onnxruntime` | onnxruntime 安装路径 |

| `--cxx11-abi <模式>` | `auto` | PyTorch C++ ABI 取值，可选 `on`、`off`、`auto`；`auto` 表示探测 torch，`on`/`off` 可显式覆盖探测结果 |

| `--help` | — | 显示帮助信息 |

<font color="#dd0000"> 注意：</font>

- `--tritonserver-version` 指定的是整个 Triton Inference Server 的版本号（如 `r24.02`），对应官方各仓库（common / core / backend）的 git tag，非 `tritonserver` 二进制的版本号。

- 带值参数（`--build-type`、`--tritonserver-version`、`--tritonserver-home-path`、`--onnxruntime-path`、`--cxx11-abi`）必须紧跟一个非空有效值（前 4 项不能以 `-` 开头），否则脚本会报错并打印帮助信息退出。

### 编译示例

```bash

# 默认参数编译（r24.02, Release）

bash build.sh



# 指定 Triton 版本编译

bash build.sh --tritonserver-version r24.02



# Release 增量编译

bash build.sh --build-type Release --incremental

```

## 执行推理

目前项目统一需要将模型转换为onnx或TensorFlow的冻结图pb文件进行在线编译。

### Torch模型转换为onnx

因昇腾目前适配并不支持最新的onnx版本，相关模型若要在NPU上推理需要用户自行导出，不要使用官方下载的onnx文件，有可能会导致模型编译、推理报错！！！

可使用torch自带能力进行导出，导出

``` python

import torch.onnx

torch.onnx.export(model,

            (image, text),

            'model.onnx',

            input_names=['image','text'],

            output_names=['unnorm_image_features',"unnorm_text_features"],

            dynamic_axes={

                'image':{0:"bs", 2:"width", 3:"height"},

                'text':{0:"bs"},

                'unnorm_image_features':{0:"bs", 2:"width", 3:"height"},

                'unnorm_text_features':{0:"bs", 2:"width", 3:"height"}

            },

            export_params=True,

            do_constant_folding=False,

            opset_version=14,

            verbose=True)

```

其中：

model.onnx 为生成的onnx文件名称；

input_names 为对应的入参名称；

output_names 为对应的出参名称；

opset_version 为使用的编译版本，默认建议选择14版本。具体请参考昇腾文档；

dynamic_axes 为动态轴，比如image 的第0轴为 batchsize，则需要声明 {0:"bs"}。

其余字段若有疑问请参考官方文档 [torch.onnx.export 接口说明](https://docs.pytorch.org/docs/stable/onnx.html)。

<font color="#dd0000"> 注意：</font>

当前版本仅支持0轴为bs。 非0轴支持动态，为了支持NPU计算过程，优先建议在声明时满足output中出现的轴名称在input中存在，或output中的轴名称为计算过程，可以通过input中已存在的值进行计算得出

- 例1：output值 'unnorm_text_features':{0:"bs", 2："width", 3："height"} 中出现的所有动态轴名称在input中均存在；

- 例2：output值 'unnorm_text_features':{0:"bs", 2："width*3600/2+height"} 中2轴为计算公式，可以通过计算得出相应的轴大小。当前仅支持 +-*/() 运算符。

若输出轴既不来自input、也无法通过计算得到（典型如 `NonZero` 的非零元素个数、CTC/CRNN 解码的时间步、`Unique` 的去重个数），该轴的形状只有在图执行完成后才能确定。此类场景**无需在config中给出具体值**，把该维写成 `-1`（或整体不配置dims，见下方表格）即可，backend 会在执行后从NPU输出的真实张量中解析形状与字节数，再按请求切分回填响应。

执行完成后会在当前路径下生成 model.onnx 模型文件。

生成的onnx文件可以使用 onnxsim 工具进行优化。

```bash
pip install onnxsim

onnxsim  model.onnx new_model.onnx

```

执行完成后会输出前后节点对比。

#### 附录：插件支持shape类型

| onnx文件shape | 示例 | config配置情况 | 支持情况 |

| ------ | ------ | ------ | ------ |

| 全静态 | [1, 3, 224, 224] | 手动配置为[1,3,224,224] | 支持动态图、静态图 |

| 全静态 | [1, 3, 224, 224] | 未配置 | 支持动态图、静态图 |

| 0轴为Batch轴，其余固定shape | [bs, 3, 224, 224] | 手动配置为[1,3,224,224] | 支持动态图、静态图 |

| 0轴为Batch轴，其余固定shape | [bs, 3, 224, 224] | 手动配置为[-1,3,224,224] | 支持动态图、静态图(拆分多batch为多个1batch进行计算) |

| 0轴为Batch轴，其余固定shape | [bs, 3, 224, 224] | 未配置 | 支持动态图、静态图(拆分多batch为多个1batch进行计算) |

| 0轴为Batch轴，其余轴有-1 | [bs, 3, width, height] | 手动配置为[1,3,224,224] | 支持动态图、静态图 |

| 0轴为Batch轴，其余轴有-1 | [bs, 3, width, height] | 手动配置为[-1,3,224,224] | 支持动态图、静态图(拆分多batch为多个1batch进行计算) |

| 0轴为Batch轴，其余轴有-1 | [bs, 3, width, height] | 手动配置为[-1,3,-1, -1] | 支持动态图，静态图不支持 |

| 无batch轴，存在-1 | input0[m,k]、input1[k,n]、output[m,n] | 手动配置为静态[2,3],[3,4] | 支持动态图，静态图 |

| 无batch轴，存在-1 | input0[m,k]、input1[k,n]、output[m,n] | 手动配置为[-1, -1],[-1, -1] | 支持动态图，静态图不支持 |

| 无batch轴，存在-1 | input0[m,k]、input1[k,n]、output[m,n] | 未配置 | 支持动态图，静态图不支持 |

| 输出轴无法由input推导（NonZero/CTC等） | [bs, 4] → [bs, 2, -1] | 输出手动配置为[2,-1] | 支持动态图（形状执行后解析） |

| 输出轴无法由input推导（NonZero/CTC等） | [bs, 4] → [bs, 2, -1] | 输出未配置 | 支持动态图（自动补全后再执行后解析） |

- 根据规范，若config中配置了max_batch_size>0 则默认0轴为BS轴，在配置中无需配置BS轴，比如input0的shape[-1, 3, 224, 224]，若配置了max_batch_size: 8,则input0 的shape配置为[3, 224, 224]; 若max_batch_size=0 或未配置，则用户需要明确bs轴为固定值或 -1。

- 表中“未配置”指 config 的 `input`/`output` 条目只写了 `name` 和 `data_type`，没有写 `dims`。此时 backend 会从 onnx 图中读取真实形状自动补全（`max_batch_size > 0` 时自动去掉0轴），无需手工填写。若某条数据既没写 `dims`、又在 onnx 里也查不到确定形状，则该维按动态维处理。

- 输出形状在执行后才能确定的场景，backend 会按 NPU 返回的真实张量解析形状和字节数；同一个合并batch内各请求的输出长度可以不同，但**同一个请求内（含其batch各样本）该输出形状必须一致**，否则该请求返回错误。

### TensorFlow模型转换为pb

TensorFlow保存图graph、权重weights的过程称为freezing，在保存过程中会产生一个protobuf文件，简称pb文件。导出并保存pb文件的方法使用的是原生TensorFlow框架的能力，下面仅简要给出一些步骤示例。

1. 保存SavedModel模型。

```python
tf.saved_model.save(network, "save_path")

```

在save_path文件夹下会生成如下文件/文件夹：

```text
|--- save_model.pb     # 保存网络结构

|--- variables         # 权重参数存储目录

|--- assets            # 所需的外部文件存储目录，例如初始化的词汇表文件

```

1. 冻结pb模型。

加载上述步骤导出的SavedModel模型，并将SavedModel模型冻结为带权重的pb模型，代码示例如下。

``` python

import tensorflow as tf

from tensorflow import keras

from tensorflow.keras import models

from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from tensorflow.python.framework import graph_util



# 加载SavedModel模型

saved_model_dir = "save_path"

model = tf.saved_model.load(saved_model_dir)

# 初始化signatures

infer = model.signatures["serving_default"]

# 冻结带权重的pb文件

frozen_func = convert_variables_to_constants_v2(infer)

tf.io.write_graph(graph_or_graph_def=frozen_func.graph,

                     logdir="./",

                     name="frozen_graph.pb",

                     as_text=False)

```

详细Tensorflow迁移请参考 [TensorFlow模型迁移](https://www.hiascend.com/document/detail/zh/TensorFlowCommunity/850/migration/tfmigr2/tfmigr2_000077.html)。

### 尝试运行

模型文件获取后，即可尝试使用triton inference server进行推理服务。

根据triton inference server规范，模型需要按照如下规范创建相应说明文件。

#### 模型目录创建

创建一个模型文件夹类似如下结构。

```text
models

└── cnclip

    ├── 1

    │   └── model.onnx # 或 model.pb

    └── config.pbtxt

```

其中：

cnclip 为模型名称

1 为模型版本

model.onnx 或 model.pb 为需要执行推理的模型文件

config.pbtxt 为模型描述，具体填写内容如下：

```json
name: "cnclip"

backend: "npu_ge"

max_batch_size: 128

input [

  {

    name: "image"

    data_type: TYPE_FP32

    dims: [3, 224, 224  ]

  }

]

output [

  {

    name: "unnorm_image_features"

    data_type: TYPE_FP32

    dims: [512 ]

  }

]

instance_group [{

  count: 1

}

]

parameters: [

{

  key: "device_ids",

  value: {string_value: "2"}

}

]



```

其中：

name 为模型名称、与models内文件夹名称保持一致

backend: 需填写npu_ge，引导server 使用该backend对模型进行推理

max_batch_size 最大bs，当第0轴为bs时填写，若采用静态图，该字段需删除

input、output 模型输入、输出名称、类型等信息。其中形状 dims 有三种写法：填具体值、填 `-1` 表示动态、或整体省略。已填写的具体值必须与onnx一致，否则会报错；写 `-1` 或省略则由 backend 自行补全/推导。

input、output 整体不填写、或只写了 name/data_type 而没写 dims 时，程序会从onnx文件中读取并自动补全（max_batch_size > 0 时自动去掉0轴），支持动态轴方式。若输出存在既不能由input推导、也无法计算的轴（NonZero、CTC解码等），该维写 `-1` 或省略即可，会在执行后按真实输出解析。限制条件详情请参考[Torch模型转换为onnx](#torch模型转换为onnx)。 <font color="#dd0000">Tensorflow 目前不支持自动获取。</font>

instance_group.count 实例数量，测试阶段可设置为1，若后期采用多流并行方案，或者多卡推理时，需要根据需要调整实例个数

parameters.device_ids 模型使用的卡id，若为多卡比如 2卡、3卡，则填写 2,3

当前版本支持动态bs，以及全静态方式。静态图通常拥有更好的性能，用户可根据业务需要进行选择：

1，若bs 为动态，可以通过配置 max_batch_size 限定最大batch，

input、output中第0轴不需要声明，比如上面示例中，image 为4维，0轴为bs，不需要声明。规范跟随triton inference server。

2，若bs为静态，则需要去掉 max_batch_size 并在input，output中声明第0轴的大小，如上例子 dims: [1，3, 224, 224  ]。静态图也支持省略 dims，由 onnx 自动补全，前提是 onnx 中对应形状为固定值；若 onnx 中该模型存在动态轴，则无法开启静态图。

在input、output全为固定shape的情况下，可以添加参数开启静态图推理：

```json
parameters: [

{

  key: "static_model",

  value: {string_value: "1"}

}

]

```

#### 模型启动

注：运行server时工作目录不要在models文件夹下执行，因执行过程中会生成meta文件导致server读取模型执行报错。

模型文件夹生成后，即可执行如下命令尝试运行推理服务：

```bash
/opt/tritonserver/bin/tritonserver --model-repository {/path/to/models} \

--http-port=9000 --grpc-port=9002 \

--backend-config=npu_ge,ge.aicoreNum="12|10" \

--backend-config=npu_ge,static_model="1" \

--backend-config=npu_ge,profiling="dynamic" \

--backend-config=npu_ge,dump_graph="1"

```

--model-repository 为模型文件夹路径，如上章节介绍，应填写 models 的路径。

可用参数可参考 triton inference server 相关文档。

在官方基础上，该插件新增了如下参数：

--backend-config=npu_ge,ge.aicoreNum 可以配置在启用静态图时，单stream使用cube、vector核数量，| 左边为cube数量，右边为vector数量，建议根据模型cv使用情况进行调整。默认关闭。

--backend-config=npu_ge,static_model 是否开启ge静态图，只有在shape全部为固定值时才能开启，config.pbtxt 也可以配置，只需配置一个。默认不开启。

--backend-config=npu_ge,profiling 是否开启profiling，若为true，则采用静态采集，程序运行后立刻开始，若为dynamic，则需要使用另一线程，具体可参考昇腾文档。 开启后会在当前目录下生成profiling文件夹。默认关闭。

--backend-config=npu_ge,dump_graph 是否dump GE图，默认关闭。

<font color="#dd0000"> 注意：ge参数分全局、session、graph 参数，当直接填写ge.xxx 时会被作为全局参数；当添加 session.ge.xxx 或 graph.ge.xxx 是会分别被作为 session、graph 参数。具体支持哪些参数请参考 [Huawei Ascend Graph构图接口 options参数说明](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0150.html)。   </font>

启动完成后，在输出中可看到相应的 http端口信息。

```text
I1113 03:06:28.108960 4560 grpc_server.cc:2519] Started GRPCInferenceService at 0.0.0.0:9002

I1113 03:06:28.109231 4560 http_server.cc:4637] Started HTTPService at 0.0.0.0:9000

I1113 03:06:28.150615 4560 http_server.cc:320] Started Metrics Service at 0.0.0.0:8002

```

#### client 调用

本节的服务使用 `cnclip` 模型、HTTP 端口 `9000`、输入 `image` 和输出 `unnorm_image_features`。在客户端环境安装依赖后，可直接执行以下命令：

```bash

pip install 'tritonclient[http]' numpy

python - <<'PY'

import numpy as np

import tritonclient.http as httpclient



image = np.random.rand(1, 3, 224, 224).astype(np.float32)

inputs = [httpclient.InferInput("image", image.shape, "FP32")]

inputs[0].set_data_from_numpy(image)

outputs = [httpclient.InferRequestedOutput("unnorm_image_features")]

with httpclient.InferenceServerClient("localhost:9000") as client:

    response = client.infer("cnclip", inputs, outputs=outputs)

    print(response.as_numpy("unnorm_image_features"))

PY

```

仓库中的 `example/client.py` 用于独立的 ResNet 示例，默认访问 `resnet` 模型和 HTTP 端口 `8000`，其运行步骤请参见 [ResNet 示例](../../example/README.md)。

## 性能测试

可以使用NVIDIA官方工具 perf_analyzer 测试 triton-inference-server 性能。

拉取镜像

```bash
export RELEASE=23.02

docker pull nvcr.io/nvidia/tritonserver:${RELEASE}-py3-sdk

docker run --rm --privileged -it --net=host nvcr.io/nvidia/tritonserver:${RELEASE}-py3-sdk

```

进入容器后，即可调用工具对模型进行测试：

```bash
perf_analyzer -m cnclip \

-x 1 \

-i http \

-u localhost:9000 \

-b 1 \

--shape image:3,224,224 \

--concurrency-range 16

```

参数如下：

-m 设置模型名称，如 cnclip \

-x 设置模型版本，根据想要测试模型的版本如实设置，如 1 \

-i 设置通信协议，选择有 http|grpc \

-u 设置通信地址url，如 localhost:9000 \

-b  设置batch size ,如果是静态shape，则不填此参数 \

--shape 指定模型输入，以输入名称区分，如 image:3,224,224 如果填写了 -b 参数，则bs维度不需要写出 \

--concurrency-range 设置并发量，可以设定为单一值，如 16；也可以通过区间加步长进行设置，如1:16:1（start:end:step）\

-v -v  打开详细日志

执行成功后，会打印出相应的吞吐信息。
