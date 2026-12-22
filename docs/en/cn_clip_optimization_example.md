# CN_CLIP Model Optimization Example

**CLIP**, short for **Contrastive Language-Image Pretraining**, was proposed by OpenAI in 2021. Its core idea is image-text contrastive learning pretraining. It is a multimodal learning model that aims to associate images with text. It can quickly implement tasks such as image-text feature similarity computation, cross-modal retrieval and zero-shot image classification. Chinese-CLIP (**CN_CLIP**) is an extremely plain open-source project, which is indeed the Chinese adaptation of CLIP, aiming to promote the multimodal development in the Chinese community. The original CLIP model is based on English image-text corpus and cannot be used for Chinese image-text feature extraction. Chinese-CLIP uses the vision-side parameters of the English CLIP and the Chinese Roberta parameters as the model initialization values.

**The optimization of the CN_CLIP model includes small-batch merging, converting a dynamic graph to a static graph, multi-stream parallelism + core locking and ENSEMBLE. AutoFusion and fusion PASS are not involved. Since the deployment is containerized, the request bs is fixed to 256 and each container has CPU restrictions, the dynamic graph optimization solution of automatic small-batch merging is not considered**

## Model Export

### Modifying the Model File

The CLIP model directory is as follows:

```text
clip

├── bert_tokenizer.py

├── configuration_bert.py

├── __init__.py

├── model_configs

│   ├── RBT3-chinese.json

│   ├── RN50.json

│   ├── RoBERTa-wwm-ext-base-chinese.json

│   ├── RoBERTa-wwm-ext-large-chinese.json

│   ├── ViT-B-16.json

│   ├── ViT-B-32.json

│   ├── ViT-H-14.json

│   ├── ViT-L-14-336.json

│   └── ViT-L-14.json

├── modeling_bert.py

├── model.py

├── utils.py

└── vocab.txt

```

Since the final purpose is deployment for inference, modify the forward return value in **model.py** as follows:

```python

def forward(self, image, text, mask_ratio=0):

    assert image is not None or text is not None, "text and image cannot both be None!"



    if image is None:

        return self.encode_text(text)

    elif text is None:

        return self.encode_image(image)

    image_features = self.encode_image(image, mask_ratio)

    text_features = self.encode_text(text)



    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    text_features = text_features / text_features.norm(dim=-1, keepdim=True)



    # return image_features, text_features, self.logit_scale.exp()

    return image_features, text_features

```

*Note: The self.logit_scale.exp() parameter has no shape, but the output shape must be set in config.pbtxt of the triton model repository, which prevents the model from running.*

### Exporting the Model

Create the model first. Select model_arch (such as ViT-B-16) and the model weight (checkpoint).

```python

# prepare the PyTorch implemented model and restore weights

model = create_model(_MODEL_INFO[args.model_arch]['struct'], checkpoint).float().eval()

```

Set the input placeholder data:

```python

# prepare empty image and text as input placeholders for ONNX

resolution = _MODEL_INFO[args.model_arch]['input_resolution']

preprocess = image_transform(resolution)

image = preprocess(Image.new('RGB', (resolution, resolution))).unsqueeze(0)

text = clip.tokenize([""], context_length=args.context_length)

```

*Note: Set resolution based on the image resolution and then call the built-in method of the clip model to convert the input into the input of the corresponding shape. The content of this input is unimportant and only serves as a placeholder.*

Export the model using torch.onnx.export:

```python

torch.onnx.export(model,

    (image, text),

    fusion_fp32_onnx_path,

    input_names=['image','text'],

    output_names=['unnorm_image_features',"unnorm_text_features"],

    dynamic_axes={

        'image':{0:"batch_size",2:"height",3:"width"},

        'text':{0:"batch_size",1:"seq_len"},

        'unnorm_image_features':{0:"batch_size",1:"unnorm_feats"},

        'unnorm_text_features':{0:"batch_size",1:"unnorm_feats"}

    },

    export_params=True,

    do_constant_folding=False,

    opset_version=14,

    verbose=True

)

```

Among them, (image.text) constitutes the model input and can be set to (image,None) as required, that is, only the image branch is exported. input_names and output_names set the model input and output names. **Do not set dynamic_axes** when exporting a static graph.

## Converting a Dynamic Graph to a Static Graph

First export the ONNX model following the steps in the Model Export section, then generate the GE graph from the model and collect Profiling data once (see the Profiling document for the collection method). Check whether the entire inference process becomes static and whether the model contains dynamic cases. If so, analyze in detail whether they can be eliminated.

The Profiling of dynamic graph execution is as follows:

![](./figures/cnclip_1.png)

It can be seen that there are many bubbles in the dynamic graph, and the hostbound problem is obvious at 1bs.

The Profiling of dynamic graph execution is as follows:

![](./figures/cnclip_2.png)

It can be seen that in one inference, the first part becomes the graph sinking mode, but part of the later graph does not sink successfully. In this case, open the op_summary_xxx.csv file to check what causes the graph sinking truncation.

![](./figures/cnclip_3.png)

It can be seen that when the Mod operation is executed, the graph changes from the preceding static mode to the dynamic mode, and the operator itself is an AI_CPU type operator. The preliminary locating result shows that Mod causes the problem. Open the onnx file to view the function of the Mod operator and open the corresponding onnx file using Netron to find the Mod.

![](./figures/cnclip_4.png)

It can be seen that the Mod is preceded by an Add computation. A is a fixed value 3, 3-1=2, and 2Mod3 = 2. Each layer is a fixed value. Therefore, the Mod node can be deleted, and the Add result 2 can be directly connected to the two nodes after Mod.

* The node deletion code can be generated by AI tools such as Deepseek. After modification, run the graph again and collect data using profiling. All nodes become static.

Throughput comparison between the two (1 instance):

1. Dynamic graph:

   ![](./figures/cnclip_5.png)

2. Static graph:

   ![](./figures/cnclip_6.png)

It can be seen that in the GE static graph scenario, a single Instance has a 2.6x throughput difference.

## Model Optimization

See the [Performance tuning methodology](performance_tuning_methodology.md#3-model-optimization) section.

## Multi-Stream Parallelism + Core Locking

Since the code framework has integrated this function, enable it by directly adding the startup command parameter. Each Stream is limited to 12 Cube cores and 10 Vector cores:

```bash

--backend-config=npu_ge,ge.aicoreNum="12|10"

```

* For the specific meaning, see [Performance tuning methodology](performance_tuning_methodology.md#4-multi-stream-parallelism--core-locking)

The performance optimization results are as follows:

1. Multi-stream parallelism + optimized static graph

   ![](./figures/cnclip_8.png)

2. Multi-stream parallelism + optimized static graph + core locking

   ![](./figures/cnclip_9.png)

It can be seen that after the number of CV cores per stream is limited, the overall throughput increases by another 35% under 8-stream parallelism.

## ENSEMBLE

For easy analysis, delete the text branch of the CLIP model and fix batch = 1. The image input shape is [1,3,224,224].

### Building the Preprocess Python Model

Add the model file and the corresponding config.pbtxt:

```bash

preprocess

|-- 1

|   `-- model.py

|-- config.pbtxt

`-- preprocess-py310.tar.gz

```

The content of config.pbtxt is as follows:

```json

name: "preprocess"

backend: "python"

input [

  {

    name: "image_binary"

    data_type: TYPE_STRING

    dims: [1]

  }

]

output [

  {

    name: "preprocessed_image"

    data_type: TYPE_FP32

    dims: [1, 3, 224, 224]

  }

]

instance_group [

  {

    count: 8

  }

]

parameters: {

  key: "EXECUTION_ENV_PATH",

  value: {string_value: "$$TRITON_MODEL_DIRECTORY/preprocess-py310.tar.gz"}

}

```

instance_group configures the number of instances of the preprocess model. More instances support higher concurrency. EXECUTION_ENV_PATH specifies the path of the Python virtual environment that the Python Model depends on for execution. The macro "$$TRITON_MODEL_DIRECTORY" indicates the model repository path, corresponding to the "preprocess-py310.tar.gz" package pre-placed in the model repository.

*Note: For how to package the Python Model virtual environment, see conda-pack in the Appendix.*

The model code is as follows:

```python

import numpy as np

from PIL import Image

import io

import triton_python_backend_utils as pb_utils





class TritonPythonModel:

    def initialize(self, args):

        """Initialize the model (load preprocessing parameters)"""

        # Default preprocessing parameters of the pretrained CLIP model (ViT-B-16 as an example)

        self.input_size = (224, 224)  # Image size

        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)  # RGB mean

        self.std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)   # RGB standard deviation



    def execute(self, requests):

        """Process inference requests: PNG decoding → preprocessing → output CLIP inputs"""

        responses = []

        for request in requests:

            # Obtain the PNG byte stream input by the client

            png_input = pb_utils.get_input_tensor_by_name(request, "image_binary")

            png_bytes_list = png_input.as_numpy()  # Shape: [batch_size], elements are bytes



            # Process each image in batches

            clip_inputs = []

            for png_bytes in png_bytes_list:

                # Decode the PNG (handle the possible Alpha channel)

                image = Image.open(io.BytesIO(png_bytes)).convert("RGB")  # Convert to RGB and discard Alpha



                # Resize to the size required by CLIP

                image = image.resize(self.input_size, Image.BILINEAR)



                # Convert to a numpy array (HWC format)

                image_np = np.array(image, dtype=np.float32)



                # Convert to the CHW format (the CLIP input is [C, H, W])

                image_np = image_np.transpose(2, 0, 1)  # (H, W, 3) → (3, H, W)



                # Normalize (subtract the mean and divide by the standard deviation)

                image_np = (image_np / 255.0 - self.mean[:, None, None]) / self.std[:, None, None]



                clip_inputs.append(image_np)



            # Stack into the batch tensor

            clip_inputs_np = np.stack(clip_inputs, axis=0)  # Shape: [batch_size, 3, 224, 224]



            # Construct the output tensor

            output_tensor = pb_utils.Tensor("preprocessed_image", clip_inputs_np)

            inference_response = pb_utils.InferenceResponse(output_tensors=[output_tensor])

            responses.append(inference_response)



        return responses



    def finalize(self):

        """Clean up resources (optional)"""

        pass

```

### Configuring ENSEMBLE

To enable the ENSEMBLE capability, add an ENSEMBLE model repository with the following structure:

```bash

clip_ensemble/

|-- 1

`-- config.pbtxt

```

The content of the config file is as follows:

```json

name: "clip_ensemble"

platform: "ensemble"

max_batch_size: 0



input [

  {

    name: "ensemble_image"

    data_type: TYPE_STRING

    dims: [1]

  }

]



output [

  {

    name: "ensemble_feats"

    data_type: TYPE_FP32

    dims: [1, 512]

  }

]



ensemble_scheduling {

  step [

    # Step 1: Preprocessing

    {

      model_name: "preprocess"

      model_version: 1

      input_map { key: "image_binary"; value: "ensemble_image" }

      output_map { key: "preprocessed_image"; value: "interm_image" }

    },

    # Step 2: CN-CLIP inference

    {

      model_name: "cn_clip"

      model_version: 1

      input_map { key: "image"; value: "interm_image" }

      output_map { key: "unnorm_image_features"; value: "ensemble_feats" }

    }

  ]

}

```

Similar to preprocessing, a postprocessing model can also be connected after the model output to convert the model output into recognition class strings, reducing the data volume returned by the server.

The original image data input to the CN_CLIP model is an RGB color image of 147KB. After being converted into a Numpy array, the byte count increases to 588KB, four times the original size. Test the throughputs of CN_CLIP and ENSEMBLE respectively:

| Model | throughput (infer/sec) |

|:------:|:-----:|

| CN_CLIP | 836.831  |

| ENSEMBLE | 847.627  |

It can be seen that the performance improves by about 10 infer/sec because the data volume change is not particularly large. When helping a customer optimize the Yolo11 model, we found that the local test throughput was good, reaching about 110 qps, but after being deployed to the environment, the throughput could not reach the theoretical value and was only about 30 qps. After problem locating, we found that the preprocessing converted the original jpg images into a tensor of [1,3,3600,3600], making the transmission the bound. The original image is generally only 500kB, but the preprocessed tensor after zooming is about 74MB. If the preprocessing is moved to the server and the preprocessing is covered in the pipeline mode through the built-in Ensemble capability of Triton, the network transmission bound caused by preprocessing can be eliminated on the server. After the transformation, we chained the preprocessing and postprocessing of yolo11 into a new service through Ensemble. This service only needs to receive the original image to directly obtain the final Text. The throughput after the transformation increased from 30 qps to 90 qps, an increase of 200%.

# Appendix

## Downloading MindStudio Insight

Download link: <https://www.hiascend.com/developer/download/community/result?module=sto%2Bcann>

![](./figures/appendix_1.png)

Download a proper version. For the detailed usage, see: <https://www.hiascend.com/document/detail/zh/mindstudio/830/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0002.html>

## Downloading Netron

Download link: <https://github.com/lutzroeder/netron>

The initial page is as follows:

![](./figures/appendix_2.png)

Open the corresponding model file to view it.

## Installing onnxsim

Installation command:

```bash

pip install onnxsim

```

Optimization command of onnxsim:

```bash

onnxsim  {*old model*} {*new model*}

```

## Installing conda-pack

The python version to be packaged by conda-pack must be the same as that built in the ge backend. The python version used in the current ge backend is 3.10. It is recommended that you use this python version when creating the runtime environment. If the version must be changed, create the corresponding stub file by referring to the official triton inference server documents.

Download conda-pack:

```bash

conda install conda-pack

```

Packaging process:

Start from the most basic conda virtual environment and package only the minimal set of dependencies for running the model to minimize the package size.

```bash

conda create --name clip_env python=3.10

```

Before downloading all dependency packages, run the following command:

```bash

export PYTHONNOUSERSITE=True

```

After all packages are installed, package the environment:

```bash

conda pack -n clip_env -o package_name.tar.gz

```

For more details, see the [conda-pack document.](https://conda.github.io/conda-pack/)
