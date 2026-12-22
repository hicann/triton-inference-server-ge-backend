# Tutorial for Running the Resnet Example

English | [简体中文](./README.md)

## Model Preparation

Download the onnx file from the following website:

<https://media.githubusercontent.com/media/onnx/models/refs/heads/main/validated/vision/classification/resnet/model/resnet18-v1-7.onnx?download=true>

Create a folder named "1" under the example/resnet folder and place the downloaded onnx file in this folder. The final directory structure is as follows:

```text
example

└── resnet

    ├── 1

    │   └── resnet18-v1-7.onnx

    └── config.pbtxt

```

## Running the Inference Service

Try running the Triton Inference Server: (It is recommended that you run it directly with the image from AscendHub)

``` shell

/opt/tritonserver/bin/tritonserver --model-repository {/path/to/example}

```

After the startup is complete, the corresponding HTTP port information is displayed in the output.

```text
I0301 14:17:48.002634 11040 grpc_server.cc:2519] Started GRPCInferenceService at 0.0.0.0:8001

I0301 14:17:48.002913 11040 http_server.cc:4637] Started HTTPService at 0.0.0.0:8000

I0301 14:17:48.044199 11040 http_server.cc:320] Started Metrics Service at 0.0.0.0:8002

```

## Client Invocation Test

Install NumPy and the Triton HTTP client in the client Python environment, and then run `client.py`. The script connects to `localhost:8000` by default.

```bash

cd example

python -m pip install 'tritonclient[http]' numpy

python client.py

```

If the execution succeeds, the following information is printed:

```text
resnetv24_dense0_fwd shape (1, 1000)

resnetv24_dense0_fwd data [[-1.4480009 -0.14706227 0.71502316 0.60883063 1.0058776 1.0106554

1.0276837 -0.89346164 -0.9704908 -0.7546704 -0.4772439 0.57412636

-0.39269644 0.37755248 -0.4234915 -0.51555425 -1.4987887 -1.698892

...

```
