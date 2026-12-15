/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */
#ifndef MODEL_STATE_H
#define MODEL_STATE_H

#include <atomic>
#include <string>
#include <memory>
#include <map>
#include <string>
#include <vector>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <unordered_map>
#include <cstdlib>
#include <unistd.h>
#include <tuple>
#include <algorithm>
#include <onnxruntime_cxx_api.h>
#include <unordered_set>
#include <vector>
#include <string>
#include "triton/backend/backend_common.h"
#include "triton/backend/backend_model_instance.h"
#include "triton/backend/backend_model.h"
#include "triton/core/tritonbackend.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "triton/backend/backend_input_collector.h"
#include "triton/backend/backend_output_responder.h"
#include "triton/common/triton_json.h"
#include "nlohmann/json.hpp"

#include "scheduler.h"

namespace triton::backend::npu_ge {

class ModelState : public BackendModel {
public:
    static TRITONSERVER_Error *Create(TRITONBACKEND_Model *triton_model, ModelState **state);
    virtual ~ModelState();
    // Get backend state

    ModelState(TRITONBACKEND_Model *triton_model);
    enum class InferMode { DYNAMICMODEL, STATICMODEL };

    enum class ModelMode {
        MAX_BATCH,  // 自动加上batch维度 pbtxt中max_batch_size>0
        MAX_BATCH_HAVE_UNKNOW_DIM,
        NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE,  // max_batch_size==0 所有张量维度0一样且不是-1
        NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM,  // max_batch_size==0 所有张量维度0一样且不是-1 其余维度包含-1(未知)
        NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE,                  // max_batch_size==0 所有张量维度0一样且是-1
        NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE_HAVE_UNKNOW_DIM,  // max_batch_size==0 所有张量维度0一样且是-1
        NO_MAX_BATCH_FIRST_NOT_SAME,  // max_batch_size==0 所有张量维度0不全一样且所有张量形状确认
        NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE,  //  max_batch_size==0 所有张量维度0不全一样且存在未知维度 两种情况 1. 首维度都是-1   2. 其他
        TENSOR_ZERO
    };

    enum class ModelType { NONE, ONNX, TENSORFLOW, CAFFE, OM, AIR };

    // 友元函数声明
    friend std::ostream &operator<<(std::ostream &os, ModelState::ModelMode mode);

    struct Express {
        std::string expressName;                                  // 表达式
        std::map<std::string, std::pair<size_t, size_t>> dimMap;  // 表达式中张量  第几输入张量第几维度索引
    };

    void SetModelMode();
    ModelMode GetModelNode()
    {
        return model_mode_;
    }

    ModelType GetModelType()
    {
        return model_type_;
    }

    // OM 动态 batch 档位（升序）；非 OM 或静态 OM 时为空
    const std::vector<uint64_t> &GetOmBatchGears() const
    {
        return om_batch_gears_;
    }

    bool HasOmDynamicGear() const
    {
        return om_has_dynamic_gear_;
    }

    // 最大档位（无档位时为 0）
    uint64_t GetOmMaxBatchGear() const
    {
        return om_max_batch_gear_;
    }

    // 某个输出在最大档下的字节数；无档位时返回 0（由调用方按实际 batch 计算）
    int64_t GetOmOutputMaxBytes(size_t index) const
    {
        return index < om_output_max_bytes_.size() ? om_output_max_bytes_[index] : 0;
    }

    // 第 index 个模型输入在最大档下的字节数
    int64_t GetOmInputMaxBytes(size_t index) const
    {
        return index < om_input_max_bytes_.size() ? om_input_max_bytes_[index] : 0;
    }

    // 档位模型隐藏输入的字节数（ascend_mbatch_shape_data），0 表示没有
    int64_t GetOmShapeInputBytes() const
    {
        return om_shape_input_bytes_;
    }

    // batch 维所在的输入索引（aclmdlSetDynamicBatchSize 用）；未设置时为 SIZE_MAX，getter 兜底返回 0
    size_t GetOmGearInputIndex() const
    {
        return om_gear_input_index_ == static_cast<size_t>(-1) ? 0 : om_gear_input_index_;
    }

    struct OnnxTensorInfo {
        std::string name_;
        size_t dtype_;
        std::vector<int64_t> dims_;
        std::vector<std::string> dim_name_;
    };

    std::string GetModelName()
    {
        return model_name_;
    }
    // 获取方法
    std::string GetModelPath()
    {
        return model_file_;
    }
    const char *GetRuntimeModelPath() const
    {
        return runtime_modeldir_;
    }
    const std::vector<int> &GetDeviceIds() const
    {
        return device_ids_;
    }
    const std::string &GetDeviceIdsStr() const
    {
        return device_ids_str_;
    }
    int GetDeviceExecBlock() const
    {
        return device_exec_block_;
    }
    int GetInstanceExecBlock() const
    {
        return instance_exec_block_;
    }
    int GetTritonThreadCount() const
    {
        return triton_thread_count_;
    }
    bool GetDeviceLB() const
    {
        return device_lb_;
    }
    InferMode GetInferMode() const
    {
        return static_cast<InferMode>(infer_mode_);
    }

    const std::unordered_map<std::string, std::string> &GetGeConfig() const
    {
        return ge_map_;
    }
    const std::unordered_map<std::string, std::string> &GetConfig() const
    {
        return process_config_map_;
    }

    size_t GetInputCount() const
    {
        return input_count_;
    }
    size_t GetOutputCount() const
    {
        return output_count_;
    }
    const std::vector<OnnxTensorInfo> &GetInputClientTensors() const
    {
        return input_client_tensor_;
    }
    const std::vector<OnnxTensorInfo> &GetOutputClientTensors() const
    {
        return output_client_tensor_;
    }

    Scheduler *GetScheduler()
    {
        return &scheduler_;
    }

    // 设置方法
    void SetInferMode(int mode)
    {
        infer_mode_ = static_cast<InferMode>(mode);
    }
    int GetInitStatus() const
    {
        return init_thread_tag_;
    }

    void SetInitStatus(int mode)
    {
        init_thread_tag_ = mode;
    }

    // 配置解析方法
    void ParseGeConfig(const std::string &json_str);
    TRITONSERVER_Error *ParseModelConfig();
    void DisposeConfig();

    bool GetGeStaticMode() const
    {
        return ge_static_mode_;
    }

    bool GetDumpData() const
    {
        return enable_dump_data_;
    }

    void SetGeStaticMode(bool mode)
    {
        ge_static_mode_ = mode;
    }

    bool GetDynamicBatchSupport()
    {
        return can_dynamic_batching;
    }
    const auto &GetInToOutMap() const noexcept
    {
        return input_dim_map_output_dim;
    }
    // 打印方法
    void PrintModelConfig();
    void PrintClientTensors(const std::vector<OnnxTensorInfo> &tensors, const std::string &tensor_type);
    struct DynamicBatching {
        std::vector<int64_t> preferred_batch_sizes;
        int64_t max_queue_delay_microseconds_;
    };
    DynamicBatching &GetDynamicmode()
    {
        return dynamic_batching_;
    }
    std::string ProcessEntry(const std::filesystem::directory_entry &entry, const std::string &extension);
    std::map<std::string, std::map<std::string, std::string>> GetGeOption()
    {
        return geOption_;
    }

    void ResetStaticMode();

private:
    // 私有辅助方法
    void ParseCmdlineConfig(const nlohmann::json &cmdline, const std::vector<std::string> &npu_ge_config);
    void SetDumpGraph(const std::string &path);
    void SetProfiling(const std::string &type, const std::string &path, const std::string &aic_metrics);
    TRITONSERVER_Error *ParseTensorInfo(common::TritonJson::Value &tensor, OnnxTensorInfo &client_tensor,
                                        bool is_input);
    TRITONSERVER_Error *ParseInputTensors(common::TritonJson::Value &inputs);
    TRITONSERVER_Error *ParseOutputTensors(common::TritonJson::Value &outputs);
    TRITONSERVER_Error *ParseDynamicBatching();
    void PrintTensorInfo(const OnnxTensorInfo &tensor, const std::string &prefix);

    void ProcessDeviceIdsConfig();
    void ProcessDeviceExecBlocksConfig();
    void ProcessInstanceExecBlocksConfig();

    void ParseInstanceGroupConfig();
    void ParseModelParametersConfig();

    void ParseParameterValue(common::TritonJson::Value &params, const std::string &key, std::string &output_value,
                             std::vector<int> &output_ids);
    void ParseParameterValue(common::TritonJson::Value &params, const std::string &key, int &output_value);

    void FindModelFile();
    void InitializeBackendConfig(TRITONBACKEND_Model *triton_model);
    void DetermineInferMode();

    std::string FindFirstFile(const std::string &path, const std::string &extension);
    std::string CheckAndReturnFile(const std::string &filePath, const std::string &extension);
    std::string SearchFileInDirectory(const std::string &path, const std::string &extension);

    const char *runtime_modeldir_ = nullptr;
    std::string model_file_ = "";

    std::vector<int> device_ids_;
    std::string device_ids_str_;
    std::map<int, ge::Session *> session_map_ = {};
    Scheduler scheduler_;
    bool device_lb_ = false;
    int device_exec_block_ = -1;
    int instance_exec_block_ = 1;
    int triton_thread_count_ = 0;
    std::unordered_map<std::string, std::string> ge_map_;
    std::unordered_map<std::string, std::string> process_config_map_;
    std::string model_name_;

    std::unordered_map<std::string, std::string> parameters_;
    InferMode infer_mode_ = InferMode::DYNAMICMODEL;
    bool ge_static_mode_ = false;
    bool enable_dump_data_ = false;
    DynamicBatching dynamic_batching_;

    void ParseOnnxInfo();
    // OM 离线模型的 IO 元信息：临时加载一次从 aclmdlDesc 读出，随后卸载
    void ParseOmInfo();
    // ParseOmInfo 的分解步骤（单函数 nbnc 行数限制）
    void InitOmAclContext(aclrtContext &context);
    std::string ParseOmInputs(aclmdlDesc *desc, bool has_gear, size_t model_input_num);
    std::string ParseOmOutputs(aclmdlDesc *desc);
    std::string CheckOmInputDims(aclmdlDesc *desc, size_t index, const aclmdlIODims &dims, bool has_gear);
    void ParseOmGearInfo(aclmdlDesc *desc, const aclmdlBatch &batch_info, bool has_gear, size_t input_num,
                         size_t model_input_num, size_t output_num);
    void LogOmIo(aclmdlDesc *desc, size_t index, const aclmdlIODims &dims, bool is_input);
    // 动态 batch 档位（OM 才有；ONNX 走 GE 编译期档位，这里为空）
    std::vector<uint64_t> om_batch_gears_;
    // OM 是否带动态档位：带档位时输入 dims 里的 -1 表示"按档位决定"
    bool om_has_dynamic_gear_ = false;
    // 带档位时 ACL 要求按最大档准备 buffer：这两个是 aclmdlDesc 报的最大字节数
    std::vector<int64_t> om_input_max_bytes_;
    std::vector<int64_t> om_output_max_bytes_;
    // 档位模型的隐藏输入 ascend_mbatch_shape_data 的字节数（0 表示没有）
    int64_t om_shape_input_bytes_ = 0;
    // 最大档位；无档位时为 0
    uint64_t om_max_batch_gear_ = 0;
    // batch 维位于哪个输入（aclmdlSetDynamicBatchSize 的 index 参数）；SIZE_MAX 表示尚未定位
    size_t om_gear_input_index_ = static_cast<size_t>(-1);
    TRITONSERVER_Error *CheckConfigIO();
    TRITONSERVER_Error *AutoCompleteConfig();
    TRITONSERVER_Error *AutoCompleteIO(const char *key, const std::vector<OnnxTensorInfo> &io_infos);
    bool HasCompleteIo(const char *key);
    TRITONSERVER_Error *AutoCompleteMaxBatch();
    TRITONSERVER_Error *PreNegativeOne();

    bool CheckDynamicBatch();

    size_t input_count_;
    size_t output_count_;
    std::vector<OnnxTensorInfo> input_client_tensor_;  // 记录配置文件
    std::vector<OnnxTensorInfo> output_client_tensor_;
    TRITONSERVER_Error *CreateInputdimToOutputdim();
    std::unordered_set<std::string> ExtractVariables(const std::string &expr);
    std::string RemoveSpaces(const std::string &str);
    bool IsValidVariableStart(char c);
    bool IsValidVariableChar(char c);
    TRITONSERVER_Error *FindOutputDim(const std::unordered_set<std::string> &umap1, Express &ex);

    size_t onnx_input_count_;
    size_t onnx_output_count_;
    std::vector<OnnxTensorInfo> input_onnx_tensor_;  // 记录模型读取
    std::vector<OnnxTensorInfo> output_onnx_tensor_;
    void LogInputDimMapOutputDim();
    int GetFirstDimNum();
    TRITONSERVER_Error *CompareInputOutput();
    bool FindMapResult(const std::string &name, std::tuple<size_t, size_t, std::string> &t1);
    void GetnegativeOne(size_t index, std::vector<int64_t> &dims_);
    bool ContainNegativeOneFromTensor(size_t index = 1);
    TRITONSERVER_Error *CheckModelMode();
    // Create 的分解步骤
    TRITONSERVER_Error *ApplyModelParameters();
    TRITONSERVER_Error *ApplyAutoCompleteConfig(TRITONBACKEND_Model *triton_model);
    TRITONSERVER_Error *InputdimToOutputdimMap(ModelState **state);
    std::vector<std::string> GetOnnxSymbolicDimension(const Ort::TypeInfo &type_info);
    void AddDimName();
    void AddNegativeOneInfo();
    void ChangeOutputdim();
    void CompareOnnxAndTxt();
    std::string PrintModelMode(ModelState::ModelMode mode);
    bool can_dynamic_batching = false;
    TRITONSERVER_Error *ProcessFindOutputDim(const std::unordered_set<std::string> &umap1, Express &ex);
    TRITONSERVER_Error *FindAndSetDim(Express &ex, const std::string &findname);
    std::vector<std::string> ProcessSymbolicDimensions(const Ort::TypeInfo &type_info);
    void LogSymbolicDimensions(const std::vector<std::string> &result);

    int FirstDimNameSame();
    ModelState::ModelType model_type_ = ModelState::ModelType::NONE;

    template <typename T>
    bool ContainNegativeOne(const std::vector<T> &output_tensors, size_t index)
    {
        bool flag = false;
        for (size_t i = 0; i < output_tensors.size(); i++) {
            auto out = output_tensors[i].dims_;
            for (size_t j = index; j < out.size(); j++) {
                if (out[j] == -1) {
                    flag = true;
                }
            }
        }
        return flag;
    }
    std::map<std::pair<size_t, size_t>, Express>
        input_dim_map_output_dim;  // key: 输出张量<第几个张量索引，张量第几维度索引> value: 计算输出维度值所需Express
    std::vector<std::pair<size_t, size_t>> negativeOne;
    ModelMode model_mode_ = ModelMode::TENSOR_ZERO;
    int init_thread_tag_ = -1;

    std::map<std::string, std::map<std::string, std::string>> geOption_;

    void SetOptions(const std::string &key, const std::string &value);
    void PrintGeOptions();
};

// 维度/维度名打印。两者都可能为空（如 rank-0 标量张量、无符号维度信息），
// 因此不能用 "先补 ', ' 再 erase(end()-2)" 的写法：空容器时 erase 会越界。
template <typename T1, typename T2>
void PrintVector(const std::vector<T1> &vec, const std::string &name, const std::vector<T2> &dimname)
{
    std::string message{"["};
    for (size_t i = 0; i < vec.size(); i++) {
        if (i != 0) {
            message += ", ";
        }
        message += std::to_string(vec[i]);
    }
    message += "]\n";
    for (size_t i = 0; i < dimname.size(); i++) {
        if (i != 0) {
            message += ", ";
        }
        message += dimname[i];
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (name + ": " + message).c_str());
}

}

#endif
