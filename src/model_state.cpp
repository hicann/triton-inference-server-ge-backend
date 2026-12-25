/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */
#include "model_state.h"

using json = nlohmann::json;
using namespace std;
namespace triton::backend::npu_ge {

// TRITONSERVER_TYPE对应索引
std::map<std::string, size_t> data_type_map = {
    {"TYPE_FP32", 11},   // TRITONSERVER_TYPE_FP32 11
    {"TYPE_FP16", 10},   // TRITONSERVER_TYPE_FP16 10
    {"TYPE_INT8", 6},    // TRITONSERVER_TYPE_INT8 6
    {"TYPE_INT16", 7},   // TRITONSERVER_TYPE_INT16 7
    {"TYPE_INT32", 8},   // TRITONSERVER_TYPE_INT32 8
    {"TYPE_INT64", 9},   // TRITONSERVER_TYPE_INT64 9
    {"TYPE_UINT8", 2},   // TRITONSERVER_TYPE_UINT8 2
    {"TYPE_UINT16", 3},  // TRITONSERVER_TYPE_UINT16 3
    {"TYPE_UINT32", 4},  // TRITONSERVER_TYPE_UINT32 4
    {"TYPE_UINT64", 5},  // TRITONSERVER_TYPE_UINT64 5
    {"TYPE_BOOL", 1},    // TRITONSERVER_TYPE_BOOL 1
    {"TYPE_STRING", 13}  // TRITONSERVER_TYPE_BYTES 13
};

std::map<size_t, string> GeDataTypeToModelConfigDataTypeMap = {
    {11, "TYPE_FP32"},  {10, "TYPE_FP16"},  {6, "TYPE_INT8"},  {7, "TYPE_INT16"},
    {8, "TYPE_INT32"},  {9, "TYPE_INT64"},  {2, "TYPE_UINT8"}, {3, "TYPE_UINT16"},
    {4, "TYPE_UINT32"}, {5, "TYPE_UINT64"}, {1, "TYPE_BOOL"},  {13, "TYPE_STRING"}};

// rank-0（标量）张量的 dims_ 为空，任何 dims_[0] 访问都会越界（issue #76）。
bool HasEmptyDims(const std::vector<ModelState::OnnxTensorInfo> &tensors)
{
    for (const auto &tensor : tensors) {
        if (tensor.dims_.empty()) {
            return true;
        }
    }
    return false;
}

// 解析执行块配置：必须是正整数。0 会让调度器选出 0 个实例，
// 后续取 instances[0] 会越界崩溃（issue #77）；非数字则会让 std::stoi 抛异常。
// 非法值这里统一告警并保留原默认值，避免把错误配置带进运行期。
bool ParseExactInt(const std::string &raw, const char *name, int &value)
{
    if (raw.empty()) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string(name) + " is empty, keep the default value").c_str());
        return false;
    }
    try {
        size_t parsed_len = 0;
        int parsed = std::stoi(raw, &parsed_len);
        if (parsed_len != raw.size()) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string(name) + " contains trailing non-integer characters: \"" + raw +
                         "\", keep the default value")
                            .c_str());
            return false;
        }
        value = parsed;
        return true;
    } catch (const std::exception &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string(name) + " is not a valid integer: \"" + raw + "\" (" + e.what() +
                     "), keep the default value")
                        .c_str());
        return false;
    }
}

bool ParsePositiveInt(const std::string &raw, const char *name, int &value)
{
    int parsed = 0;
    if (!ParseExactInt(raw, name, parsed)) {
        return false;
    }
    if (parsed <= 0) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string(name) + " must be a positive integer, got \"" + raw +
                     "\", keep the default value")
                        .c_str());
        return false;
    }
    value = parsed;
    return true;
}

size_t GetType(ONNXTensorElementDataType type)
{
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            return data_type_map["TYPE_FP32"];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
            return data_type_map["TYPE_UINT8"];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
            return data_type_map["TYPE_INT8"];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
            return data_type_map["TYPE_UINT16"];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
            return data_type_map["TYPE_INT16"];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            return data_type_map["TYPE_INT32"];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            return data_type_map["TYPE_INT64"];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
            return data_type_map["TYPE_FP16"];
        default:
            return static_cast<size_t>(TRITONSERVER_TYPE_INVALID);
    }
}

std::vector<std::string> Split(const std::string &s, char delimiter);

bool ParseDeviceIdList(const std::string &raw, const char *name, std::vector<int> &device_ids)
{
    std::vector<int> parsed_ids;
    std::vector<std::string> dev_ids_str = Split(raw, ',');
    if (dev_ids_str.empty()) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string(name) + " contains no valid device IDs: \"" + raw + "\"").c_str());
        return false;
    }
    for (const auto &dev_id_str : dev_ids_str) {
        int dev_id = -1;
        if (!ParseExactInt(dev_id_str, name, dev_id) || dev_id < 0) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string(name) + " has invalid device ID: \"" + dev_id_str +
                         "\", keep previous device_ids")
                            .c_str());
            return false;
        }
        parsed_ids.push_back(dev_id);
    }
    device_ids.swap(parsed_ids);
    return true;
}

std::vector<std::string> Split(const std::string &s, char delimiter)
{
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (getline(tokenStream, token, delimiter)) {
        if (!token.empty()) {
            tokens.push_back(token);
        }
    }
    return tokens;
}

void ModelState::SetDumpGraph(const std::string &path)
{
    LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("use dump_graph ")).c_str());
    // Validate path safety (prevent command injection)
    if (path.empty() || path.find(";") != std::string::npos || path.find("&") != std::string::npos ||
        path.find("|") != std::string::npos) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "Error: Path contains unsafe characters or is empty");
        return;
    }
    // Set graph dump path
    setenv("DUMP_GRAPH_PATH", path.c_str(), 1);
    // Set print model flag
    setenv("PRINT_MODEL", "1", 1);
    // Set GE graph dump level
    setenv("DUMP_GE_GRAPH", "2", 1);
    // Set graph dump level
    setenv("DUMP_GRAPH_LEVEL", "2", 1);
    // Clean up dump directory
    std::string cleanup_cmd = "rm -rf " + path + "/* 2>/dev/null";
    int result = system(cleanup_cmd.c_str());
    if (result != 0) {
        LOG_MESSAGE(
            TRITONSERVER_LOG_WARN,
            (std::string("Warning: Problem occurred while cleaning directory, command: ") + cleanup_cmd).c_str());
        // Don't return false here because the directory might just be empty
    } else {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("Successfully cleaned directory: ") + path).c_str());
    }
}

void ModelState::SetProfiling(const std::string &type = "true", const std::string &path = "",
                              const std::string &aic_metrics = "PipeUtilization")
{
    LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("use profiling ")).c_str());
    setenv("PROFILING_MODE", type.c_str(), 1);
    // 如果提供了路径，设置性能分析选项
    if (!path.empty()) {
        // 构建PROFILING_OPTIONS JSON字符串
        std::string profiling_options = "{";
        profiling_options += "\"output\":\"" + path + "\"";
        profiling_options += ", \"training_trace\":\"on\"";
        profiling_options += ", \"task_trace\":\"on\"";
        profiling_options += ", \"aicpu\":\"on\"";
        profiling_options += ", \"fp_point\":\"\"";
        profiling_options += ", \"bp_point\":\"\"";
        profiling_options += ", \"aic_metrics\":\"" + aic_metrics + "\"";
        profiling_options += ", \"runtime_api\":\"on\"";
        profiling_options += "}";
        setenv("PROFILING_OPTIONS", profiling_options.c_str(), 1);
    }
    pid_t pid = getpid();  // 获取当前进程ID，返回值为 pid_t 类型
    LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("Current Process ID: ") + std::to_string(pid)).c_str());
}

// 解析GE配置
void ModelState::ParseGeConfig(const std::string &json_str)
{
    std::vector<std::string> npu_ge_config = {"device_ids",   "device_exec_blocks", "instance_exec_blocks",
                                              "static_model", "dump_graph",         "profiling",
                                              "dump_data"};
    try {
        json j = json::parse(json_str);
        if (j.contains("cmdline") && j["cmdline"].is_object()) {
            ParseCmdlineConfig(j["cmdline"], npu_ge_config);
        }
    } catch (const json::parse_error &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, (std::string("JSON parsing error: ") + e.what()).c_str());
    } catch (const exception &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, (std::string("Error occurred: ") + e.what()).c_str());
    }
}

void ModelState::SetOptions(const std::string &key, const std::string &value)
{
    vector<string> options = {"global.", "session.", "graph."};
    for (auto &option : options) {
        if (key.find(option) != std::string::npos) {
            string front = key.substr(0, option.size() - 1);
            string back = key.substr(option.size());
            geOption_[front][back] = value;
        }
    }
}

// 解析命令行配置
void ModelState::ParseCmdlineConfig(const json &cmdline, const std::vector<std::string> &npu_ge_config)
{
    std::string ge_pre = "ge.";
    for (auto &[key, value] : cmdline.items()) {
        if (key.size() >= ge_pre.size() && key.substr(0, ge_pre.size()) == ge_pre && value.is_string()) {
            LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                        (std::string("ge config ") + "key:" + key + " value: " + value.get<string>()).c_str());
            ge_map_[key] = value.get<string>();
        }
        if (std::find(npu_ge_config.begin(), npu_ge_config.end(), key) != npu_ge_config.end()) {
            process_config_map_[key] = value.get<string>();
            LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                        (std::string("npu_ge config ") + "key: " + key + " value: " + value.get<string>()).c_str());
            if (key == "static_model" && value.get<string>() == "1") {
                LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("use ge static_model ")).c_str());
                SetGeStaticMode(true);
            }
            if (key == "dump_graph" && value.get<string>() == "1") {
                SetDumpGraph("./dump_graph");
            }
            if (key == "dump_data" && value.get<string>() == "1") {
                enable_dump_data_ = true;
            }
            if (key == "profiling") {
                SetProfiling(value.get<string>(), "./profiling", "PipeUtilization");
            }
        }
        SetOptions(key, value.get<string>());
    }
}

// 解析单个张量信息
TRITONSERVER_Error *ModelState::ParseTensorInfo(common::TritonJson::Value &tensor, OnnxTensorInfo &client_tensor,
                                                bool is_input)
{
    std::string name;
    RETURN_IF_ERROR(tensor.MemberAsString("name", &name));
    client_tensor.name_ = name;

    std::string data_type;
    RETURN_IF_ERROR(tensor.MemberAsString("data_type", &data_type));
    // operator[] 遇到未知类型会静默插入 0，把非法 data_type 变成一个无效 dtype 继续跑；
    // 这里改成查不到就报错，配合上面 ParseModelConfig 的错误传播才能真正拦住畸形 config
    const auto dtype_iter = data_type_map.find(data_type);
    if (dtype_iter == data_type_map.end()) {
        return TRITONSERVER_ErrorNew(
            TRITONSERVER_ERROR_INVALID_ARG,
            (std::string("unknown data_type '") + data_type + "' for " + (is_input ? "input" : "output") + " '" +
             name + "'")
                .c_str());
    }
    client_tensor.dtype_ = dtype_iter->second;

    common::TritonJson::Value dims;
    RETURN_IF_ERROR(tensor.MemberAsArray("dims", &dims));

    std::string log_prefix = is_input ? "Input" : "Output";
    LOG_MESSAGE(
        TRITONSERVER_LOG_VERBOSE,
        (std::string("  ") + log_prefix + " Name: " + name + ", Data Type: " + data_type + ", Dims: [").c_str());

    for (size_t j = 0; j < dims.ArraySize(); j++) {
        int64_t dim;
        RETURN_IF_ERROR(dims.IndexAsInt(j, &dim));
        client_tensor.dims_.push_back(dim);
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("  dim") + std::to_string(j) + ": " + std::to_string(dim)).c_str());
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("]")).c_str());

    return nullptr;
}

// 解析输入张量
TRITONSERVER_Error *ModelState::ParseInputTensors(common::TritonJson::Value &inputs)
{
    input_count_ = inputs.ArraySize();
    input_client_tensor_.resize(input_count_);

    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Inputs:")).c_str());
    for (size_t i = 0; i < inputs.ArraySize(); i++) {
        common::TritonJson::Value input;
        RETURN_IF_ERROR(inputs.IndexAsObject(i, &input));
        RETURN_IF_ERROR(ParseTensorInfo(input, input_client_tensor_[i], true));
    }
    return nullptr;
}

// 解析输出张量
TRITONSERVER_Error *ModelState::ParseOutputTensors(common::TritonJson::Value &outputs)
{
    output_count_ = outputs.ArraySize();
    output_client_tensor_.resize(output_count_);

    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Outputs:")).c_str());
    for (size_t i = 0; i < outputs.ArraySize(); i++) {
        common::TritonJson::Value output;
        RETURN_IF_ERROR(outputs.IndexAsObject(i, &output));
        RETURN_IF_ERROR(ParseTensorInfo(output, output_client_tensor_[i], false));
    }
    return nullptr;
}

TRITONSERVER_Error *ModelState::ParseDynamicBatching()
{
    triton::common::TritonJson::Value value;
    bool found_dynamic_batching = ModelConfig().Find("dynamic_batching", &value);
    LOG_MESSAGE(
        TRITONSERVER_LOG_VERBOSE,
        (std::string("found_dynamic_batching :") + std::to_string(static_cast<int>(found_dynamic_batching))).c_str());
    triton::common::TritonJson::Value outputs;
    if (found_dynamic_batching) {
        // Both fields are optional in Triton model configs; an omitted
        // max_queue_delay_microseconds defaults to zero and must not drop
        // preferred_batch_size. Errors are only propagated when a field is
        // present but malformed.
        common::TritonJson::Value delay_value;
        if (value.Find("max_queue_delay_microseconds", &delay_value)) {
            int64_t delay_microseconds = 0;
            RETURN_IF_ERROR(delay_value.AsInt(&delay_microseconds));
            dynamic_batching_.max_queue_delay_microseconds_ = delay_microseconds;
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("max_queue_delay_microseconds :") +
                                                   std::to_string(static_cast<int>(delay_microseconds)))
                                                      .c_str());
        }

        common::TritonJson::Value dims;
        if (value.Find("preferred_batch_size", &dims)) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string(" preferred_batch_size:  Dims: [")).c_str());
            for (size_t j = 0; j < dims.ArraySize(); j++) {
                int64_t dim;
                RETURN_IF_ERROR(dims.IndexAsInt(j, &dim));

                LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                            (std::string("  dim") + std::to_string(j) + ": " + std::to_string(dim)).c_str());
                dynamic_batching_.preferred_batch_sizes.emplace_back(dim);
            }
            sort(dynamic_batching_.preferred_batch_sizes.begin(), dynamic_batching_.preferred_batch_sizes.end());
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("]")).c_str());
        }
    }
    return nullptr;
}

TRITONSERVER_Error *ModelState::ParseModelConfig()
{
    common::TritonJson::Value inputs;
    common::TritonJson::Value outputs;
    // 这里的每一步都可能失败（config 字段缺失/类型不对）。以前六个返回值都被丢掉再无条件
    // return nullptr，结果既泄漏 TRITONSERVER_Error 对象，又让调用方拿着解析到一半的
    // input_client_tensor_ 继续初始化（issue #89）。
    RETURN_IF_ERROR(model_config_.MemberAsArray("input", &inputs));
    RETURN_IF_ERROR(model_config_.MemberAsArray("output", &outputs));
    RETURN_IF_ERROR(model_config_.MemberAsString("name", &model_name_));
    RETURN_IF_ERROR(ParseInputTensors(inputs));
    RETURN_IF_ERROR(ParseOutputTensors(outputs));
    RETURN_IF_ERROR(ParseDynamicBatching());
    LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("max_batch_size ") + std::to_string(MaxBatchSize())).c_str());

    return nullptr;
}

// 打印张量信息
void ModelState::PrintTensorInfo(const OnnxTensorInfo &tensor, const std::string &prefix)
{
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (prefix + "Name: " + tensor.name_).c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (prefix + "Data Type: " + std::to_string(tensor.dtype_)).c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (prefix + "Dimensions: ").c_str());

    if (tensor.dims_.empty()) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (prefix + "  None").c_str());
    } else {
        for (size_t i = 0; i < tensor.dims_.size(); ++i) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                        (prefix + "  dim" + std::to_string(i) + ": " + std::to_string(tensor.dims_[i])).c_str());
        }
    }
}

void ModelState::PrintClientTensors(const std::vector<OnnxTensorInfo> &tensors, const std::string &tensor_type)
{
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("=== ") + tensor_type + " Tensors ===").c_str());
    for (const auto &tensor : tensors) {
        PrintTensorInfo(tensor, "  ");
    }
}

void ModelState::PrintModelConfig()
{
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("PrintModelConfig ::::::  start")).c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                (std::string("runtime_modeldir_ :") + std::string(runtime_modeldir_)).c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("device_ids_ :") + device_ids_str_).c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                (std::string("input_count_ ") + std::to_string(static_cast<int>(input_count_))).c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                (std::string("output_count_ ") + std::to_string(static_cast<int>(output_count_))).c_str());
    LOG_MESSAGE(
        TRITONSERVER_LOG_VERBOSE,
        (std::string("can_dynamic_batching: ") + std::to_string(static_cast<int>(can_dynamic_batching))).c_str());

    for (const auto &[key, value] : parameters_) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Key: ") + key + ", Value: " + value).c_str());
    }

    PrintClientTensors(input_client_tensor_, "Input");
    PrintClientTensors(output_client_tensor_, "Output");

    if (TRITONSERVER_LogIsEnabled(TRITONSERVER_LOG_VERBOSE)) {
        triton::common::TritonJson::WriteBuffer buffer;
        ModelConfig().PrettyWrite(&buffer);
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Default Config:\n") + buffer.Contents()).c_str());
    }
}

// 处理设备ID配置
void ModelState::ProcessDeviceIdsConfig()
{
    if (GetConfig().count("device_ids")) {
        if (!ParseDeviceIdList(GetConfig().at("device_ids"), "device_ids", device_ids_)) {
            return;
        }
        LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                    (std::string("backend-config set device_ids ") + GetConfig().at("device_ids")).c_str());
    }
}

// 处理设备执行块配置
void ModelState::ProcessDeviceExecBlocksConfig()
{
    if (GetConfig().count("device_exec_blocks")) {
        int value = 0;
        if (!ParsePositiveInt(GetConfig().at("device_exec_blocks"), "device_exec_blocks", value)) {
            return;
        }
        device_exec_block_ = value;
        LOG_MESSAGE(
            TRITONSERVER_LOG_INFO,
            (std::string("backend-config set device_exec_blocks ") + GetConfig().at("device_exec_blocks")).c_str());
    }
}

// 处理实例执行块配置
void ModelState::ProcessInstanceExecBlocksConfig()
{
    if (GetConfig().count("instance_exec_blocks")) {
        int value = 0;
        if (!ParsePositiveInt(GetConfig().at("instance_exec_blocks"), "instance_exec_blocks", value)) {
            return;
        }
        instance_exec_block_ = value;
        LOG_MESSAGE(
            TRITONSERVER_LOG_INFO,
            (std::string("backend-config set instance_exec_block_ ") + GetConfig().at("instance_exec_blocks")).c_str());
    }
}

void ModelState::DisposeConfig()
{
    ProcessDeviceIdsConfig();
    ProcessDeviceExecBlocksConfig();
    ProcessInstanceExecBlocksConfig();
}

// 解析实例组配置
void ModelState::ParseInstanceGroupConfig()
{
    triton::common::TritonJson::Value instance_group;
    if (ModelConfig().Find("instance_group", &instance_group)) {
        for (size_t i = 0; i < instance_group.ArraySize(); ++i) {
            triton::common::TritonJson::Value instance_obj;
            instance_group.IndexAsObject(i, &instance_obj);
            int64_t count_str;
            instance_obj.MemberAsInt("count", &count_str);
            triton_thread_count_ += count_str;
        }
    }
}

// 解析模型参数配置
void ModelState::ParseModelParametersConfig()
{
    triton::common::TritonJson::Value params;
    if (model_config_.Find("parameters", &params)) {
        ParseParameterValue(params, "device_ids", device_ids_str_, device_ids_);
        ParseParameterValue(params, "device_exec_blocks", device_exec_block_);
        ParseParameterValue(params, "instance_exec_blocks", instance_exec_block_);
        // 执行块必须是正整数：0 会让调度器选出 0 个实例，请求阶段越界崩溃（issue #77）。
        // device_exec_blocks 的默认值 -1 表示"按实例数自动推导"，此处保留该语义。
        if (device_exec_block_ == 0 || device_exec_block_ < -1) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("device_exec_blocks must be -1 or a positive integer, got ") +
                         std::to_string(device_exec_block_) + ", fallback to -1")
                            .c_str());
            device_exec_block_ = -1;
        }
        if (instance_exec_block_ <= 0) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("instance_exec_blocks must be a positive integer, got ") +
                         std::to_string(instance_exec_block_) + ", fallback to 1")
                            .c_str());
            instance_exec_block_ = 1;
        }
        int tmp_infer_mode = static_cast<int>(infer_mode_);
        ParseParameterValue(params, "static_model", tmp_infer_mode);
        if (tmp_infer_mode == 1) {
            SetGeStaticMode(true);
        }
        std::string tmp;
        TRITONSERVER_Error *error = GetParameterValue(params, "dump_graph", &tmp);
        if (error == nullptr && tmp == "1") {
            SetDumpGraph("./dump_graph");
        }
        error = GetParameterValue(params, "profiling", &tmp);
        if (error == nullptr && (tmp == "dynamic" || tmp == "true")) {
            SetProfiling(tmp, "./profiling", "PipeUtilization");
        }
        error = GetParameterValue(params, "dump_data", &tmp);
        if (error == nullptr && tmp == "1") {
            enable_dump_data_ = true;
        }
    }
}

void ModelState::PrintGeOptions()
{
    for (const auto &outer_pair : geOption_) {
        const std::string &outer_key = outer_pair.first;
        const std::map<std::string, std::string> &inner_map = outer_pair.second;
        for (const auto &inner_pair : inner_map) {
            const std::string &inner_key = inner_pair.first;
            const std::string &output_value = inner_pair.second;
            // 使用 LOG_MESSAGE 打印日志
            LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                        (std::string("options ") + outer_key + "." + inner_key + " " + output_value).c_str());
        }
    }
}

// 解析参数值（字符串类型）
void ModelState::ParseParameterValue(common::TritonJson::Value &params, const std::string &key,
                                     std::string &output_value, std::vector<int> &output_ids)
{
    std::string raw_value;
    TRITONSERVER_Error *error = GetParameterValue(params, key, &raw_value);
    if (error == nullptr) {
        if (!ParseDeviceIdList(raw_value, key.c_str(), output_ids)) {
            return;
        }
        output_value = raw_value;
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("parse ") + key + " " + output_value).c_str());
    } else {
        TRITONSERVER_ErrorDelete(error);
    }
}

// 解析参数值（整数类型）
void ModelState::ParseParameterValue(common::TritonJson::Value &params, const std::string &key, int &output_value)
{
    std::string tmp;
    TRITONSERVER_Error *error = GetParameterValue(params, key, &tmp);
    if (error == nullptr) {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("parse ") + key + " " + tmp).c_str());
        (void)ParseExactInt(tmp, key.c_str(), output_value);
    } else {
        TRITONSERVER_ErrorDelete(error);
    }
}

// 查找模型文件
void ModelState::FindModelFile()
{
    model_file_ = FindFirstFile(std::string(runtime_modeldir_), ".onnx");
    if (model_file_ != "") {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("find onnx path: ") + model_file_).c_str());
        model_type_ = ModelState::ModelType::ONNX;
        return;
    }
    model_file_ = FindFirstFile(std::string(runtime_modeldir_), ".pb");
    if (model_file_ != "") {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("find tensorflow pb path: ") + model_file_).c_str());
        model_type_ = ModelState::ModelType::TENSORFLOW;
        return;
    }
    // 离线模型：已经由 ATC 编译好，加载后不需再建图
    model_file_ = FindFirstFile(std::string(runtime_modeldir_), ".om");
    if (model_file_ != "") {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("find om path: ") + model_file_).c_str());
        model_type_ = ModelState::ModelType::OM;
        return;
    }

    TRITONSERVER_Error *error =
        TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, "can't find model file in model path!");
    TRITONSERVER_ErrorDelete(error);
    if (model_file_ == "") {
        throw std::runtime_error("Model file not found: dir path " + std::string(runtime_modeldir_));
    }
}

// ACL 的数据类型映射到 Triton 的 dtype 编号（与 data_type_map 一致）
size_t AclDataTypeToTriton(aclDataType type)
{
    switch (type) {
        case ACL_FLOAT: return data_type_map["TYPE_FP32"];
        case ACL_FLOAT16: return data_type_map["TYPE_FP16"];
        case ACL_INT8: return data_type_map["TYPE_INT8"];
        case ACL_INT16: return data_type_map["TYPE_INT16"];
        case ACL_INT32: return data_type_map["TYPE_INT32"];
        case ACL_INT64: return data_type_map["TYPE_INT64"];
        case ACL_UINT8: return data_type_map["TYPE_UINT8"];
        case ACL_UINT16: return data_type_map["TYPE_UINT16"];
        case ACL_UINT32: return data_type_map["TYPE_UINT32"];
        case ACL_UINT64: return data_type_map["TYPE_UINT64"];
        case ACL_BOOL: return data_type_map["TYPE_BOOL"];
        // 返回 0 表示不支持：调用方必须报错，不能猜一个类型（猜错会让字节数算错）
        default: return 0;
    }
}

// 打印 OM 单个输入/输出的名称、维度与字节数
void ModelState::LogOmIo(aclmdlDesc *desc, size_t index, const aclmdlIODims &dims, bool is_input)
{
    std::string dims_str;
    for (size_t k = 0; k < dims.dimCount; k++) {
        dims_str += std::to_string(dims.dims[k]) + " ";
    }
    const std::string &name = is_input ? input_onnx_tensor_[index].name_ : output_onnx_tensor_[index].name_;
    const size_t bytes =
        is_input ? aclmdlGetInputSizeByIndex(desc, index) : aclmdlGetOutputSizeByIndex(desc, index);
    LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                (std::string("om ") + (is_input ? "input " : "output ") + std::to_string(index) + ": " + name +
                 " dims[" + dims_str + "] size " + std::to_string(bytes))
                    .c_str());
}

// 检查单个 OM 输入的动态维与 H/W 档位，返回空串表示通过。
// 目前只支持"动态维在第 0 维、且仅一个输入带动态维"，其余组合明确拒绝。
std::string ModelState::CheckOmInputDims(aclmdlDesc *desc, size_t index, const aclmdlIODims &dims, bool has_gear)
{
    if (has_gear) {
        for (size_t k = 0; k < dims.dimCount; k++) {
            if (dims.dims[k] != -1) {
                continue;
            }
            if (k != 0) {
                return "om input " + std::to_string(index) + " (" + input_onnx_tensor_[index].name_ +
                       ") has dynamic dim at position " + std::to_string(k) +
                       "; only the batch dim (position 0) is supported, recompile with a fixed shape or keep the "
                       "dynamic dim first";
            }
            // aclmdlSetDynamicBatchSize 一次只作用于一个输入，第二个动态 batch 维会算出错值
            if (om_gear_input_index_ != SIZE_MAX && om_gear_input_index_ != index) {
                return "om has dynamic batch dim on more than one input (" +
                       std::to_string(om_gear_input_index_) + " and " + std::to_string(index) +
                       "); only a single dynamic batch dim is supported";
            }
            om_gear_input_index_ = index;
        }
    }
    // H/W 动态档位走另一套接口（aclmdlSetDynamicHWSize），这里明确拒绝而不是运行期失败
    aclmdlHW hw_info{};
    if (aclmdlGetDynamicHW(desc, index, &hw_info) == ACL_SUCCESS && hw_info.hwCount > 0) {
        return "om input " + std::to_string(index) + " (" + input_onnx_tensor_[index].name_ + ") has " +
               std::to_string(hw_info.hwCount) +
               " dynamic H/W gears, which are not supported; recompile with fixed height/width";
    }
    return std::string();
}

// 解析 OM 的输入元信息，返回空串表示成功
std::string ModelState::ParseOmInputs(aclmdlDesc *desc, bool has_gear, size_t model_input_num)
{
    input_onnx_tensor_.resize(model_input_num);
    for (size_t i = 0; i < model_input_num; i++) {
        const size_t dtype = AclDataTypeToTriton(aclmdlGetInputDataType(desc, i));
        if (dtype == 0) {
            return "unsupported om input dtype at index " + std::to_string(i) + ", acl type " +
                   std::to_string(static_cast<int>(aclmdlGetInputDataType(desc, i)));
        }
        aclmdlIODims dims{};
        aclmdlGetInputDims(desc, i, &dims);
        const char *name = aclmdlGetInputNameByIndex(desc, i);
        input_onnx_tensor_[i].name_ = (name != nullptr) ? name : "";
        input_onnx_tensor_[i].dtype_ = dtype;
        input_onnx_tensor_[i].dims_.assign(dims.dims, dims.dims + dims.dimCount);

        const std::string dim_error = CheckOmInputDims(desc, i, dims, has_gear);
        if (!dim_error.empty()) {
            return dim_error;
        }
        LogOmIo(desc, i, dims, true);
    }
    return std::string();
}

// 解析 OM 的输出元信息，返回空串表示成功
std::string ModelState::ParseOmOutputs(aclmdlDesc *desc)
{
    const size_t output_num = aclmdlGetNumOutputs(desc);
    output_onnx_tensor_.resize(output_num);
    for (size_t i = 0; i < output_num; i++) {
        const size_t out_dtype = AclDataTypeToTriton(aclmdlGetOutputDataType(desc, i));
        if (out_dtype == 0) {
            return "unsupported om output dtype at index " + std::to_string(i) + ", acl type " +
                   std::to_string(static_cast<int>(aclmdlGetOutputDataType(desc, i)));
        }
        aclmdlIODims dims{};
        aclmdlGetOutputDims(desc, i, &dims);
        const char *name = aclmdlGetOutputNameByIndex(desc, i);
        output_onnx_tensor_[i].name_ = (name != nullptr) ? name : "";
        output_onnx_tensor_[i].dtype_ = out_dtype;
        output_onnx_tensor_[i].dims_.assign(dims.dims, dims.dims + dims.dimCount);
        LogOmIo(desc, i, dims, false);
    }
    return std::string();
}

// 记录动态 batch 档位与各 IO 的最大档字节数（ACL 要求按最大档准备 buffer）
void ModelState::ParseOmGearInfo(aclmdlDesc *desc, const aclmdlBatch &batch_info, bool has_gear, size_t input_num,
                                 size_t model_input_num, size_t output_num)
{
    om_batch_gears_.clear();
    om_input_max_bytes_.clear();
    om_output_max_bytes_.clear();
    om_has_dynamic_gear_ = has_gear;
    if (!has_gear) {
        return;
    }
    std::string gears_str;
    for (size_t i = 0; i < batch_info.batchCount; i++) {
        om_batch_gears_.push_back(batch_info.batch[i]);
        if (batch_info.batch[i] > om_max_batch_gear_) {
            om_max_batch_gear_ = batch_info.batch[i];
        }
        gears_str += std::to_string(batch_info.batch[i]) + " ";
    }
    LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("om dynamic batch gears: ") + gears_str).c_str());

    for (size_t i = 0; i < model_input_num; i++) {
        om_input_max_bytes_.push_back(static_cast<int64_t>(aclmdlGetInputSizeByIndex(desc, i)));
    }
    for (size_t i = 0; i < output_num; i++) {
        om_output_max_bytes_.push_back(static_cast<int64_t>(aclmdlGetOutputSizeByIndex(desc, i)));
    }
    om_shape_input_bytes_ = static_cast<int64_t>(aclmdlGetInputSizeByIndex(desc, input_num - 1));
    LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                (std::string("om gear input bytes: ") + std::to_string(om_shape_input_bytes_)).c_str());
}

// 为读 OM 描述符准备 ACL 环境，失败直接抛异常
void ModelState::InitOmAclContext(aclrtContext &context)
{
    aclError acl_ret = aclInit(nullptr);
    if (acl_ret != ACL_SUCCESS) {
        throw std::runtime_error("aclInit failed for om, ret " + std::to_string(acl_ret));
    }
    acl_ret = aclrtSetDevice(0);
    if (acl_ret != ACL_SUCCESS) {
        aclFinalize();
        throw std::runtime_error("aclrtSetDevice failed for om, ret " + std::to_string(acl_ret));
    }
    acl_ret = aclrtCreateContext(&context, 0);
    if (acl_ret != ACL_SUCCESS) {
        aclFinalize();
        throw std::runtime_error("aclrtCreateContext failed for om, ret " + std::to_string(acl_ret));
    }
    aclrtSetCurrentContext(context);
}

// OM 是 ATC 编译好的离线模型，输入输出元信息只能从 aclmdlDesc 读到，
// 而拿 desc 必须先加载模型。这里临时加载一次、读完立即卸载；正式加载在 ModelInstanceState。
void ModelState::ParseOmInfo()
{
    aclrtContext context = nullptr;
    InitOmAclContext(context);

    uint32_t model_id = 0;
    aclError acl_ret = aclmdlLoadFromFile(model_file_.c_str(), &model_id);
    if (acl_ret != ACL_SUCCESS) {
        aclrtDestroyContext(context);
        aclFinalize();
        throw std::runtime_error("load om failed: " + model_file_ + ", ret " + std::to_string(acl_ret));
    }

    aclmdlDesc *desc = aclmdlCreateDesc();
    aclmdlGetDesc(desc, model_id);

    // 读完 desc 后统一的失败出口：先释放再抛，避免异常路径泄漏 ACL 资源
    auto fail = [desc, model_id, context](const std::string &message) {
        aclmdlDestroyDesc(desc);
        aclmdlUnload(model_id);
        aclrtDestroyContext(context);
        aclFinalize();
        throw std::runtime_error(message);
    };

    // 带档位的 OM 会多一个隐藏输入 ascend_mbatch_shape_data（位于输入末尾），
    // 它不是模型的真实输入，config 里不该出现，也不能为它建 tensor
    aclmdlBatch batch_info{};
    const bool has_gear = (aclmdlGetDynamicBatch(desc, &batch_info) == ACL_SUCCESS && batch_info.batchCount > 0);
    const size_t input_num = aclmdlGetNumInputs(desc);
    if (input_num == 0) {
        fail("om model has no input");
    }
    const size_t model_input_num = has_gear ? (input_num - 1) : input_num;

    const std::string input_error = ParseOmInputs(desc, has_gear, model_input_num);
    if (!input_error.empty()) {
        fail(input_error);
    }
    const std::string output_error = ParseOmOutputs(desc);
    if (!output_error.empty()) {
        fail(output_error);
    }
    ParseOmGearInfo(desc, batch_info, has_gear, input_num, model_input_num, aclmdlGetNumOutputs(desc));

    aclmdlDestroyDesc(desc);
    aclmdlUnload(model_id);
    aclrtDestroyContext(context);
    aclFinalize();
}

// 确定推理模式
void ModelState::DetermineInferMode()
{
    if (MaxBatchSize() > 0) {
        SetInferMode(0);
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("use dynamic_batchsize ")).c_str());
    } else {
        SetInferMode(1);
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("use static_batchsize ")).c_str());
    }
}

// 初始化后端配置
void ModelState::InitializeBackendConfig(TRITONBACKEND_Model *triton_model)
{
    TRITONBACKEND_Backend *backend;
    THROW_IF_BACKEND_MODEL_ERROR(TRITONBACKEND_ModelBackend(triton_model, &backend));

    TRITONSERVER_Message *backend_config_message;
    TRITONBACKEND_BackendConfig(backend, &backend_config_message);

    const char *buffer;
    size_t byte_size;
    TRITONSERVER_MessageSerializeToJson(backend_config_message, &buffer, &byte_size);

    if (TRITONSERVER_LogIsEnabled(TRITONSERVER_LOG_VERBOSE)) {
        triton::common::TritonJson::Value json_root;
        json_root.Parse(buffer, byte_size);
        triton::common::TritonJson::WriteBuffer pretty_buffer;
        json_root.PrettyWrite(&pretty_buffer);

        LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                    (std::string("backend configuration:\n") + pretty_buffer.Contents()).c_str());
    }

    TRITONBACKEND_ArtifactType artifact_type;
    THROW_IF_BACKEND_MODEL_ERROR(TRITONBACKEND_ModelRepository(triton_model, &artifact_type, &runtime_modeldir_));

    ParseGeConfig(std::string(buffer));
}

int ModelState::GetFirstDimNum()
{
    // 空维度张量（rank-0）没有"首维度"，跳过取首维度的比较，
    // 走下面的兜底分支返回 INT_MAX - 1，由 SetModelMode 判成 TENSOR_ZERO
    // 并在加载阶段给出明确错误，而不是越界崩溃。
    if (input_client_tensor_.size() > 0 && output_client_tensor_.size() > 0 &&
        !HasEmptyDims(input_client_tensor_)) {
        int64_t compare = input_client_tensor_[0].dims_[0];
        int flag = 0;
        for (size_t i = 0; i < input_client_tensor_.size(); i++) {
            if (compare != input_client_tensor_[i].dims_[0]) {
                flag = 1;
                break;
            }
        }
        if (flag == 1) {
            return INT_MAX;
        }
        return compare;
    }
    if (input_onnx_tensor_.size() > 0 && output_onnx_tensor_.size() > 0 && !HasEmptyDims(input_onnx_tensor_)) {
        int64_t compare = input_onnx_tensor_[0].dims_[0];
        int flag = 0;
        for (size_t i = 0; i < input_onnx_tensor_.size(); i++) {
            if (compare != input_onnx_tensor_[i].dims_[0]) {
                flag = 1;
                break;
            }
        }
        if (flag == 1) {
            return INT_MAX;
        }
        return compare;
    } else {
        return INT_MAX - 1;
    }
}

// 非维度0中包含-1
bool ModelState::ContainNegativeOneFromTensor(size_t index)
{
    if (input_client_tensor_.size() > 0 && output_client_tensor_.size() > 0) {
        return ContainNegativeOne(output_client_tensor_, index);
    }

    if (input_onnx_tensor_.size() > 0 && output_onnx_tensor_.size() > 0) {
        if (MaxBatchSize() > 0) {
            index = 1;
        }
        return ContainNegativeOne(output_onnx_tensor_, index);
    }

    return false;
}

// -1 未读取到有效数值 0 不相等 1 相等
int ModelState::FirstDimNameSame()
{
    if (input_onnx_tensor_.size() > 0 && output_onnx_tensor_.size() > 0) {
        string compare = input_onnx_tensor_[0].dim_name_[0];
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("compare ") + compare).c_str());
        int flag = 0;
        for (size_t i = 0; i < input_onnx_tensor_.size(); i++) {
            LOG_MESSAGE(
                TRITONSERVER_LOG_VERBOSE,
                (std::string("input_onnx_tensor_[i].dim_name_[0] ") + input_onnx_tensor_[i].dim_name_[0]).c_str());
            if (compare != input_onnx_tensor_[i].dim_name_[0]) {
                flag = 1;
                break;
            }
        }
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("flag ") + std::to_string(flag)).c_str());
        if (flag == 1) {
            return 0;
        }
        return 1;
    }
    return -1;
}

void ModelState::SetModelMode()
{
    if (MaxBatchSize() > 0) {
        if (ContainNegativeOneFromTensor(0)) {
            model_mode_ = ModelMode::MAX_BATCH_HAVE_UNKNOW_DIM;
        } else {
            model_mode_ = ModelMode::MAX_BATCH;
        }
        return;
    }
    int res = GetFirstDimNum();
    if (res == INT_MAX) {
        if (ContainNegativeOneFromTensor(0)) {
            model_mode_ = ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE;
        } else {
            model_mode_ = ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME;
        }
    } else if (res == INT_MAX - 1) {
        model_mode_ = ModelMode::TENSOR_ZERO;
    } else if (res == -1) {
        // 判断-1的dim_name_是否一致
        int ret = FirstDimNameSame();
        if (ret == -1) {
            model_mode_ = ModelMode::TENSOR_ZERO;
        } else if (ret == 0) {
            model_mode_ = ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE;
        } else if (ContainNegativeOneFromTensor()) {
            model_mode_ = ModelMode::NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE_HAVE_UNKNOW_DIM;
        } else {
            model_mode_ = ModelMode::NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE;
        }
    } else {
        if (ContainNegativeOneFromTensor()) {
            model_mode_ = ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM;
        } else {
            model_mode_ = ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE;
        }
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Current mode ") + PrintModelMode(model_mode_)).c_str());
}

void ModelState::ResetStaticMode()
{
    if (!(MaxBatchSize() > 0)) {
        if (input_client_tensor_.size() > 0 && output_client_tensor_.size() > 0) {
            if (!ContainNegativeOne(input_client_tensor_, 0) && !ContainNegativeOne(output_client_tensor_, 0)) {
                SetGeStaticMode(true);
                return;
            }
        }

        if (input_onnx_tensor_.size() > 0 && output_onnx_tensor_.size() > 0) {
            if (!ContainNegativeOne(input_onnx_tensor_, 0) && !ContainNegativeOne(output_onnx_tensor_, 0)) {
                SetGeStaticMode(true);
                return;
            }
        }
    }
}

ModelState::ModelState(TRITONBACKEND_Model *triton_model) : BackendModel(triton_model), scheduler_()
{
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("ModelState ::::::  start")).c_str());

    InitializeBackendConfig(triton_model);
    DisposeConfig();
    // 构造函数没法返回错误码，转成异常上抛（ModelState::Create 会捕获并转成 TRITONSERVER_Error）
    TRITONSERVER_Error *config_error = ParseModelConfig();
    if (config_error != nullptr) {
        const std::string config_message = TRITONSERVER_ErrorMessage(config_error);
        TRITONSERVER_ErrorDelete(config_error);
        throw std::runtime_error("failed to parse model config: " + config_message);
    }
    ParseInstanceGroupConfig();
    ParseModelParametersConfig();
    FindModelFile();
    DetermineInferMode();
    if (model_type_ == ModelState::ModelType::ONNX) {
        ParseOnnxInfo();
    } else if (model_type_ == ModelState::ModelType::OM) {
        ParseOmInfo();
    }
    SetModelMode();
    ResetStaticMode();
}

// 检查是否为文件并返回路径
std::string ModelState::CheckAndReturnFile(const std::string &filePath, const std::string &extension)
{
    if (filePath.size() >= extension.size() && filePath.substr(filePath.size() - extension.size()) == extension) {
        return filePath;  // 返回副本，安全
    }
    return "";  // 返回空字符串表示未找到
}

// 在目录中搜索ONNX文件
std::string ModelState::SearchFileInDirectory(const std::string &path, const std::string &extension)
{
    for (const auto &entry : std::filesystem::directory_iterator(path)) {
        std::string result = ProcessEntry(entry, extension);
        if (!result.empty()) {
            return result;
        }
    }
    return "";  // 返回空字符串表示未找到
}

std::string ModelState::ProcessEntry(const std::filesystem::directory_entry &entry, const std::string &extension)
{
    try {
        if (entry.is_directory()) {
            std::string result = FindFirstFile(entry.path().string(), extension);
            if (!result.empty()) {
                return result;
            }
        } else if (entry.is_regular_file()) {
            std::string result = CheckAndReturnFile(entry.path().string(), extension);
            if (!result.empty()) {
                return result;
            }
        }
    } catch (const std::filesystem::filesystem_error &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, ("Error accessing file: " + std::string(e.what())).c_str());
        // 返回空字符串表示处理失败，但不抛出异常
        return "";
    } catch (const std::exception &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, ("General error: " + std::string(e.what())).c_str());
        return "";
    }
    return "";
}

// 递归查找第一个.onnx文件
std::string ModelState::FindFirstFile(const std::string &path, const std::string &extension)
{
    try {
        if (!std::filesystem::exists(path)) {
            return "";
        }

        if (!std::filesystem::is_directory(path)) {
            return CheckAndReturnFile(path, extension);
        }

        return SearchFileInDirectory(path, extension);
    } catch (const std::filesystem::filesystem_error &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, ("File system error: " + std::string(e.what())).c_str());
    }

    return "";
}

// 移除字符串中的所有空格
std::string ModelState::RemoveSpaces(const std::string &str)
{
    std::string result;
    for (char c : str) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            result += c;
        }
    }
    return result;
}

// 检查字符是否可以作为变量名的开头
bool ModelState::IsValidVariableStart(char c)
{
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

// 检查字符是否可以作为变量名的一部分
bool ModelState::IsValidVariableChar(char c)
{
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

std::unordered_set<std::string> ModelState::ExtractVariables(const std::string &expr)
{
    std::unordered_set<std::string> variables;
    std::string cleanedExpr = RemoveSpaces(expr);

    size_t i = 0;
    while (i < cleanedExpr.size()) {
        // 检查是否可能是变量名的开始
        if (IsValidVariableStart(cleanedExpr[i])) {
            std::string varName;

            // 提取完整的变量名
            while (i < cleanedExpr.size() && IsValidVariableChar(cleanedExpr[i])) {
                varName += cleanedExpr[i];
                i++;
            }

            // 添加到集合中
            if (!varName.empty()) {
                variables.insert(varName);
            }
        } else {
            i++;
        }
    }

    return variables;
}

// 根据记录和pbtxt的获取值进行对比

TRITONSERVER_Error *ModelState::FindOutputDim(const std::unordered_set<std::string> &umap1, Express &ex)
{
    return ProcessFindOutputDim(umap1, ex);
}

TRITONSERVER_Error *ModelState::ProcessFindOutputDim(const std::unordered_set<std::string> &umap1, Express &ex)
{
    // 处理每个查找名称
    for (auto it = umap1.begin(); it != umap1.end(); it++) {
        string findname = *it;
        TRITONSERVER_Error *error = FindAndSetDim(ex, findname);
        if (error != nullptr) {
            return error;
        }
    }
    return nullptr;
}

TRITONSERVER_Error *ModelState::FindAndSetDim(Express &ex, const string &findname)
{
    int flag = 0;
    for (size_t i = 0; i < input_client_tensor_.size(); i++) {
        std::vector<std::string> v2 = input_client_tensor_[i].dim_name_;

        for (size_t j = 0; j < v2.size(); j++) {
            if (v2[j] == findname) {
                ex.dimMap[findname] = make_pair(i, j);
                flag = 1;
                break;
            }
        }
        if (flag == 1) {
            break;
        }
    }

    if (flag == 0) {
        return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNSUPPORTED, (findname + " have not find ").c_str());
    }
    return nullptr;
}

void ModelState::LogInputDimMapOutputDim()
{
    for (const auto &[output_tensor_dim, express] : input_dim_map_output_dim) {
        // Output input dimension and corresponding expression information
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "----------------------------------------");
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("Output mapping: Tensor ") + std::to_string(output_tensor_dim.first) + " dimension " +
                     std::to_string(output_tensor_dim.second) + " -> Expression: " + express.expressName)
                        .c_str());
        for (const auto &[tensor_name, tensor_dim] : express.dimMap) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                        (std::string("    Tensor '") + tensor_name + "' ->input Tensor " +
                         std::to_string(tensor_dim.first) + " dimension " + std::to_string(tensor_dim.second))
                            .c_str());
        }

        // Separator line
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "----------------------------------------");
    }
}

void ModelState::AddNegativeOneInfo()
{
    for (size_t i = 0; i < output_count_; i++) {
        auto &onnxInfo = output_client_tensor_[i].dims_;
        for (size_t j = 0; j < onnxInfo.size(); j++) {
            if (onnxInfo[j] == -1) {
                negativeOne.push_back({i, j});
            }
        }
    }
}

TRITONSERVER_Error *ModelState::CreateInputdimToOutputdim()
{
    AddNegativeOneInfo();
    LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                (std::string("negativeOne.size() ") + std::to_string(negativeOne.size())).c_str());
    for (size_t i = 0; i < negativeOne.size(); i++) {
        pair<size_t, size_t> p1 = negativeOne[i];
        // dim_name_ 可能比 dims_ 短（ONNX 没有给该输出全部维度符号名），越界会让进程崩掉
        const std::vector<std::string> &dim_names = output_client_tensor_[p1.first].dim_name_;
        string temp = p1.second < dim_names.size() ? dim_names[p1.second] : string();
        if (temp == "") {
            // 没有符号名的 -1 维无法用表达式推导，保留到执行后从 GE 的输出形状里取
            LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                        (std::string("Tensor ") + to_string(p1.first) + ": " + output_client_tensor_[p1.first].name_ +
                         " dimension " + to_string(p1.second) + " key is empty, shape will be resolved after execution")
                            .c_str());
            continue;
        }
        if (output_client_tensor_[p1.first].dims_[p1.second] != -1) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                        (std::string("Tensor ") + to_string(p1.first) + ": " + output_client_tensor_[p1.first].name_ +
                         " dimension " + to_string(p1.second) + " is not -1")
                            .c_str());
            return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNSUPPORTED, (std::string("-1 dim find error")).c_str());
        }
        unordered_set<std::string> umap1 = ExtractVariables(temp);
        Express ex;
        ex.expressName = temp;
        TRITONSERVER_Error *find_error = FindOutputDim(umap1, ex);
        if (find_error != nullptr) {
            // 表达式里的符号维在输入里找不到（NonZero/Unique 这类形状与输入无关的输出），
            // 说明该维的形状只能在 GE 执行完之后才能知道，跳过表达式映射、交给执行期处理
            LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                        (std::string("Tensor ") + to_string(p1.first) + ": " + output_client_tensor_[p1.first].name_ +
                         " dimension " + to_string(p1.second) + " refers to '" + temp +
                         "' which is not an input dimension, shape will be resolved after execution")
                            .c_str());
            TRITONSERVER_ErrorDelete(find_error);
            continue;
        }
        input_dim_map_output_dim[{p1.first, p1.second}] = ex;
    }
    LogInputDimMapOutputDim();
    return nullptr;
}

TRITONSERVER_Error *ModelState::CheckModelMode()
{
    if (model_mode_ == ModelMode::TENSOR_ZERO) {
        return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_UNSUPPORTED,
                                     (std::string("not support model_mode_") + PrintModelMode(model_mode_)).c_str());
    }
    return nullptr;
}

TRITONSERVER_Error *ModelState::InputdimToOutputdimMap(ModelState **state)
{
    if (model_mode_ == ModelMode::MAX_BATCH || model_mode_ == ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE ||
        model_mode_ == ModelMode::NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE ||
        model_mode_ == ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME) {
        // No need to process, keep input_client_tensor_ settings
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Current mode ") + PrintModelMode(model_mode_)).c_str());
    }
    if (model_mode_ == ModelMode::MAX_BATCH_HAVE_UNKNOW_DIM ||
        model_mode_ == ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM ||
        model_mode_ == ModelMode::NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE_HAVE_UNKNOW_DIM ||
        model_mode_ == ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Current mode ") + PrintModelMode(model_mode_)).c_str());
        RETURN_IF_ERROR((*state)->CreateInputdimToOutputdim());
    }
    return nullptr;
}

void ModelState::ChangeOutputdim()
{
    int index = 0;
    ModelState::ModelMode modelmode = GetModelNode();
    if (modelmode == ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE ||
        modelmode ==
            ModelMode::
                NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM) {  // 2 NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE 3 NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM
        index = 1;
    }
    for (size_t i = 0; i < output_client_tensor_.size(); i++) {
        if (static_cast<size_t>(index) >= output_client_tensor_[i].dim_name_.size()) {
            // 该输出没有对应的符号名（例如运行期才确定形状），不需要改表达式
            continue;
        }
        output_client_tensor_[i].dim_name_[index] = "((seq_len*1)-0)/1";
    }
}

// 对比onnx的信息核配置信息 修改与onnx不一样的地方
void ModelState::CompareOnnxAndTxt()
{
    int count = 0;
    if (input_count_ != input_onnx_tensor_.size()) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("input_count_ mismatch ") + to_string(input_count_) + " " +
                                               to_string(input_onnx_tensor_.size()))
                                                  .c_str());
        return;
    }
    if (output_count_ != output_onnx_tensor_.size()) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("output_count_ mismatch") + to_string(output_count_) + " " +
                                               to_string(output_onnx_tensor_.size()))
                                                  .c_str());
        return;
    }
    for (size_t i = 0; i < input_count_; i++) {
        std::vector<int64_t> &v1 = input_client_tensor_[i].dims_;
        std::vector<int64_t> &v2 = input_onnx_tensor_[i].dims_;
        for (size_t j = 0; j < v1.size(); j++) {
            if (v1[j] != v2[j] && v2[j] != -1 && v1[j] == -1) {
                v1[j] = v2[j];
                count++;
                LOG_MESSAGE(TRITONSERVER_LOG_WARN, (std::string("replace ") + "input tensor " + to_string(i) +
                                                    " dimension " + to_string(j) + " replaced with " + to_string(v2[j]))
                                                       .c_str());
            }
        }
    }
    for (size_t i = 0; i < output_count_; i++) {
        std::vector<int64_t> &v1 = output_client_tensor_[i].dims_;
        std::vector<int64_t> &v2 = output_onnx_tensor_[i].dims_;
        for (size_t j = 0; j < v1.size(); j++) {
            if (v1[j] != v2[j] && v2[j] != -1 && v1[j] == -1) {
                v1[j] = v2[j];
                count++;
                LOG_MESSAGE(TRITONSERVER_LOG_WARN, (std::string("replace ") + "output tensor " + to_string(i) +
                                                    " dimension " + to_string(j) + " replaced with " + to_string(v2[j]))
                                                       .c_str());
            }
        }
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Replaced ") + to_string(count) + " dimensions").c_str());
    if (count > 0) {
        SetModelMode();
    }
}

std::string ModelState::PrintModelMode(ModelState::ModelMode mode)
{
    switch (mode) {
        case ModelState::ModelMode::MAX_BATCH:
            return "MAX_BATCH";
        case ModelState::ModelMode::MAX_BATCH_HAVE_UNKNOW_DIM:
            return "MAX_BATCH_HAVE_UNKNOW_DIM";
        case ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE:
            return "NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE";
        case ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM:
            return "NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM";
        case ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE:
            return "NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE";
        case ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE_HAVE_UNKNOW_DIM:
            return "NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE_HAVE_UNKNOW_DIM";
        case ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME:
            return "NO_MAX_BATCH_FIRST_NOT_SAME";
        case ModelState::ModelMode::TENSOR_ZERO:
            return "TENSOR_ZERO";
        case ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE:
            return "NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE";
        default:
            return "UNKNOWN_MODEL_MODE: " + to_string(static_cast<int>(mode));
    }
}

// 把 config 里的 parameters 逐项应用到模型选项上（等待中的取值失败只记录日志，不阻断加载）
TRITONSERVER_Error *ModelState::ApplyModelParameters()
{
    triton::common::TritonJson::Value parameters;
    ModelConfig().Find("parameters", &parameters);
    vector<string> member_names;
    TRITONJSON_STATUSTYPE status = parameters.Members(&member_names);
    if (status != TRITONJSON_STATUSSUCCESS) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "Failed to obtain JSON object member name");
    }
    for (size_t i = 0; i < member_names.size(); i++) {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, ("Member name: " + member_names[i]).c_str());
        string tmp_str;
        TRITONSERVER_Error *error = GetParameterValue(parameters, member_names[i], &tmp_str);
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, ("Member value: " + tmp_str).c_str());
        if (error == nullptr) {
            SetOptions(member_names[i], tmp_str);
        } else {
            TRITONSERVER_ErrorDelete(error);
        }
    }
    return nullptr;
}

// 按 triton 的 auto-complete 开关补全 config。ONNX 与 OM 都能提供 IO 元信息
// （OM 从 aclmdlDesc 读），TensorFlow 暂不支持。
TRITONSERVER_Error *ModelState::ApplyAutoCompleteConfig(TRITONBACKEND_Model *triton_model)
{
    bool auto_complete_config = false;
    RETURN_IF_ERROR(TRITONBACKEND_ModelAutoCompleteConfig(triton_model, &auto_complete_config));
    if (!auto_complete_config) {
        return nullptr;
    }
    if (GetModelType() != ModelState::ModelType::ONNX && GetModelType() != ModelState::ModelType::OM) {
        return nullptr;
    }
    LOG_MESSAGE(TRITONSERVER_LOG_INFO, "start auto complete onnx config");
    RETURN_IF_ERROR(AutoCompleteConfig());
    ModelMode modelmode = GetModelNode();
    if (modelmode != ModelMode::MAX_BATCH && modelmode != ModelMode::MAX_BATCH_HAVE_UNKNOW_DIM &&
        modelmode != ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME &&
        modelmode != ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE) {
        RETURN_IF_ERROR(PreNegativeOne());
    }
    RETURN_IF_ERROR(SetModelConfig());
    return nullptr;
}

TRITONSERVER_Error *ModelState::Create(TRITONBACKEND_Model *triton_model, ModelState **state)
{
    try {
        *state = new ModelState(triton_model);
    } catch (const BackendModelException &ex) {
        RETURN_ERROR_IF_TRUE(ex.err_ == nullptr, TRITONSERVER_ERROR_INTERNAL,
                             std::string("unexpected nullptr in BackendModelException"));
        RETURN_IF_ERROR(ex.err_);
    } catch (const std::exception &ex) {
        RETURN_ERROR_IF_TRUE(true, TRITONSERVER_ERROR_INTERNAL,
                             std::string("Failed to create model state: ") + ex.what());
    } catch (...) {
        RETURN_ERROR_IF_TRUE(true, TRITONSERVER_ERROR_INTERNAL,
                             std::string("Failed to create model state due to unknown non-standard exception."));
    }
    RETURN_IF_ERROR((*state)->CheckModelMode());
    RETURN_IF_ERROR((*state)->ApplyModelParameters());
    RETURN_IF_ERROR((*state)->ApplyAutoCompleteConfig(triton_model));
    (*state)->CheckDynamicBatch();
    (*state)->PrintModelConfig();
    (*state)->PrintGeOptions();
    RETURN_IF_ERROR((*state)->InputdimToOutputdimMap(state));

    return nullptr;  // success
}

ModelState::~ModelState()
{
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("ModelState ~ start: ")).c_str());
}

std::vector<std::string> ModelState::GetOnnxSymbolicDimension(const Ort::TypeInfo &type_info)
{
    std::vector<std::string> result;
    try {
        result = ProcessSymbolicDimensions(type_info);
    } catch (const Ort::Exception &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("GetSymbolicDimensions() not available:  ") + e.what()).c_str());
    }
    return result;
}

std::vector<std::string> ModelState::ProcessSymbolicDimensions(const Ort::TypeInfo &type_info)
{
    std::vector<std::string> result;
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    std::vector<const char *> raw_dims = tensor_info.GetSymbolicDimensions();

    result.reserve(raw_dims.size());
    for (const char *dim : raw_dims) {
        result.push_back(dim ? std::string(dim) : "unknown");
    }

    LogSymbolicDimensions(result);
    return result;
}

void ModelState::LogSymbolicDimensions(const std::vector<std::string> &result)
{
    if (!result.empty()) {
        std::string dimensions = "Dimension: ";
        for (size_t j = 0; j < result.size(); j++) {
            if (j > 0) {
                dimensions += ", ";
            }
            dimensions += result[j];
        }
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, dimensions.c_str());
    } else {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("No symbolic dimension information")).c_str());
    }
}
bool ModelState::FindMapResult(const std::string &name, std::tuple<size_t, size_t, std::string> &t1)
{
    size_t len = input_onnx_tensor_.size();
    if (name == "") {
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        OnnxTensorInfo &in = input_onnx_tensor_[i];
        vector<std::string> &in_dim_name = in.dim_name_;
        for (size_t j = 1; j < in_dim_name.size(); j++) {
            if (in_dim_name[j].find(name) != string::npos) {
                t1 = (make_tuple(i, j, in_dim_name[j]));
                return true;
            }
        }
    }
    return false;
}

void ModelState::ParseOnnxInfo()
{
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ModelIOInfo");

    // 创建会话
    Ort::SessionOptions session_options;
    Ort::Session session(env, model_file_.c_str(), session_options);

    // 获取输入输出数量
    onnx_input_count_ = session.GetInputCount();
    onnx_output_count_ = session.GetOutputCount();

    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, model_name_.c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, ("onnx_input_count_: " + to_string(onnx_input_count_)).c_str());
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, ("onnx_output_count_: " + to_string(onnx_output_count_)).c_str());

    input_onnx_tensor_.resize(onnx_input_count_);
    output_onnx_tensor_.resize(onnx_output_count_);

    for (size_t i = 0; i < onnx_input_count_; ++i) {
        // 读取数据名称
        input_onnx_tensor_[i].name_ = session.GetInputNames()[i];

        // 获取数据类型
        Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        ONNXTensorElementDataType type = tensor_info.GetElementType();
        input_onnx_tensor_[i].dtype_ = GetType(type);

        // 获取数据形状
        input_onnx_tensor_[i].dims_ = tensor_info.GetShape();
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, ("Input tensor" + to_string(i) + " Dimension info: ").c_str());
        input_onnx_tensor_[i].dim_name_ = GetOnnxSymbolicDimension(type_info);
    }

    for (size_t i = 0; i < onnx_output_count_; ++i) {
        // 读取数据名称
        output_onnx_tensor_[i].name_ = session.GetOutputNames()[i];

        // 获取数据类型
        Ort::TypeInfo type_info = session.GetOutputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        ONNXTensorElementDataType type = tensor_info.GetElementType();
        output_onnx_tensor_[i].dtype_ = GetType(type);

        // 获取数据形状
        output_onnx_tensor_[i].dims_ = tensor_info.GetShape();
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, ("Output tensor" + to_string(i) + " Dimension info: ").c_str());
        output_onnx_tensor_[i].dim_name_ = GetOnnxSymbolicDimension(type_info);
    }
}

TRITONSERVER_Error *ModelState::CheckConfigIO()
{
    if (input_count_ == 0 || output_count_ == 0) {
        return nullptr;
    }

    for (size_t i = 0; i < input_count_; ++i) {
        for (size_t j = 0; j < input_client_tensor_[i].dims_.size(); ++j) {
            if (!(input_client_tensor_[i].dims_[j] == input_onnx_tensor_[i].dims_[j] ||
                  input_onnx_tensor_[i].dims_[j] == -1)) {
                return TRITONSERVER_ErrorNew(
                    TRITONSERVER_ERROR_UNSUPPORTED,
                    (input_client_tensor_[i].name_ + " have invalid input dim at: " + std::to_string(j),
                     "it should be " + std::to_string(input_onnx_tensor_[i].dims_[j]))
                        .c_str());
            }
        }
    }

    for (size_t i = 0; i < output_count_; ++i) {
        for (size_t j = 0; j < output_client_tensor_[i].dims_.size(); ++j) {
            if (!(output_client_tensor_[i].dims_[j] == output_onnx_tensor_[i].dims_[j] ||
                  output_onnx_tensor_[i].dims_[j] == -1)) {
                return TRITONSERVER_ErrorNew(
                    TRITONSERVER_ERROR_UNSUPPORTED,
                    (output_client_tensor_[i].name_ + " have invalid output dim at: " + std::to_string(j),
                     "it should be " + std::to_string(output_onnx_tensor_[i].dims_[j]))
                        .c_str());
            }
        }
    }

    return nullptr;
}

TRITONSERVER_Error *ModelState::PreNegativeOne()
{
    for (size_t i = 0; i < input_count_; ++i) {
        if (input_client_tensor_[i].dims_[0] == -1) {
            input_client_tensor_[i].dims_.erase(input_client_tensor_[i].dims_.begin());
            if (!input_client_tensor_[i].dim_name_.empty()) {
                input_client_tensor_[i].dim_name_.erase(input_client_tensor_[i].dim_name_.begin());
            }
        }
    }
    for (size_t i = 0; i < output_count_; ++i) {
        if (output_client_tensor_[i].dims_[0] == -1) {
            output_client_tensor_[i].dims_.erase(output_client_tensor_[i].dims_.begin());
            if (!output_client_tensor_[i].dim_name_.empty()) {
                output_client_tensor_[i].dim_name_.erase(output_client_tensor_[i].dim_name_.begin());
            }
        }
    }

    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "before input and output config:");
    for (const auto &tensor : input_client_tensor_) {
        PrintVector(tensor.dims_, tensor.name_, tensor.dim_name_);
    }
    for (const auto &tensor : output_client_tensor_) {
        PrintVector(tensor.dims_, tensor.name_, tensor.dim_name_);
    }

    return nullptr;
}

static void CopyDimName(std::vector<std::string> &client_dim_name,
                        const std::vector<std::string> &onnx_dim_name, size_t start)
{
    if (start >= onnx_dim_name.size()) {
        return;
    }
    client_dim_name.assign(onnx_dim_name.begin() + start, onnx_dim_name.end());
}

void ModelState::AddDimName()
{
    size_t start = (MaxBatchSize() > 0) ? 1 : 0;
    for (size_t i = 0; i < input_client_tensor_.size(); i++) {
        if (input_client_tensor_[i].dim_name_.size() == 0) {
            CopyDimName(input_client_tensor_[i].dim_name_, input_onnx_tensor_[i].dim_name_, start);
        }
    }
    for (size_t i = 0; i < output_client_tensor_.size(); i++) {
        if (output_client_tensor_[i].dim_name_.size() == 0) {
            CopyDimName(output_client_tensor_[i].dim_name_, output_onnx_tensor_[i].dim_name_, start);
        }
    }
}

// 判断配置里已有的 input/output 是否信息完整（name、data_type、非空 dims）。
// 只有完全完整时才跳过自动补全，否则按 ONNX 重新填写，避免“配置里写了名字
// 但没写 dims”这种最常见的半配置场景被当成无需补全。
bool ModelState::HasCompleteIo(const char *key)
{
    common::TritonJson::Value ios;
    if (!ModelConfig().Find(key, &ios)) {
        return false;
    }

    size_t io_count = ios.ArraySize();
    if (io_count == 0) {
        return false;
    }

    for (size_t i = 0; i < io_count; i++) {
        common::TritonJson::Value io;
        if (ios.IndexAsObject(i, &io) != TRITONJSON_STATUSSUCCESS) {
            return false;
        }

        std::string name;
        if (io.MemberAsString("name", &name) != TRITONJSON_STATUSSUCCESS || name.empty()) {
            return false;
        }

        std::string data_type;
        if (io.MemberAsString("data_type", &data_type) != TRITONJSON_STATUSSUCCESS || data_type.empty()) {
            return false;
        }

        common::TritonJson::Value dims;
        if (io.MemberAsArray("dims", &dims) != TRITONJSON_STATUSSUCCESS || dims.ArraySize() == 0) {
            return false;
        }
    }

    return true;
}

TRITONSERVER_Error *ModelState::AutoCompleteConfig()
{
    const bool need_input = !HasCompleteIo("input");
    const bool need_output = !HasCompleteIo("output");
    if (!need_input && !need_output) {
        AddDimName();
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "no need auto config");
        return nullptr;  // success
    }

    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "Start AutoCompleteConfig!");
    ModelState::ModelMode modelmode = GetModelNode();
    if (need_input) {
        RETURN_IF_ERROR(AutoCompleteIO("input", input_onnx_tensor_));
        input_client_tensor_ = input_onnx_tensor_;
        input_count_ = input_onnx_tensor_.size();

        if (modelmode == ModelMode::MAX_BATCH || modelmode == ModelMode::MAX_BATCH_HAVE_UNKNOW_DIM) {
            for (size_t i = 0; i < input_count_; i++) {
                input_client_tensor_[i].dims_.erase(input_client_tensor_[i].dims_.begin());
            }
        }
    }

    if (need_output) {
        RETURN_IF_ERROR(AutoCompleteIO("output", output_onnx_tensor_));
        output_client_tensor_ = output_onnx_tensor_;
        output_count_ = output_onnx_tensor_.size();
        if (modelmode == ModelMode::MAX_BATCH || modelmode == ModelMode::MAX_BATCH_HAVE_UNKNOW_DIM) {
            for (size_t i = 0; i < output_count_; i++) {
                output_client_tensor_[i].dims_.erase(output_client_tensor_[i].dims_.begin());
            }
        }
    }

    AddDimName();
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "after input and output config:");
    for (const auto &tensor : input_client_tensor_) {
        PrintVector(tensor.dims_, tensor.name_, tensor.dim_name_);
    }
    for (const auto &tensor : output_client_tensor_) {
        PrintVector(tensor.dims_, tensor.name_, tensor.dim_name_);
    }

    // 打印更新后的ModelConfig
    if (TRITONSERVER_LogIsEnabled(TRITONSERVER_LOG_VERBOSE)) {
        triton::common::TritonJson::WriteBuffer buffer;
        RETURN_IF_ERROR(ModelConfig().PrettyWrite(&buffer));
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("AutoCompleteConfig:\n") + buffer.Contents()).c_str());
    }

    return nullptr;
}

TRITONSERVER_Error *ModelState::AutoCompleteIO(const char *key, const std::vector<OnnxTensorInfo> &io_infos)
{
    triton::common::TritonJson::Value existing_ios;
    bool found_ios = ModelConfig().Find(key, &existing_ios);

    triton::common::TritonJson::Value ios(ModelConfig(), triton::common::TritonJson::ValueType::ARRAY);

    for (const auto &tensor : io_infos) {
        triton::common::TritonJson::Value io(ModelConfig(), triton::common::TritonJson::ValueType::OBJECT);

        RETURN_IF_ERROR(io.AddString("name", tensor.name_));

        RETURN_IF_ERROR(io.AddString("data_type", GeDataTypeToModelConfigDataTypeMap[tensor.dtype_]));

        triton::common::TritonJson::Value dims(ModelConfig(), triton::common::TritonJson::ValueType::ARRAY);

        if (MaxBatchSize() != 0) {
            for (size_t i = 1; i < tensor.dims_.size(); ++i) {
                RETURN_IF_ERROR(dims.AppendInt(tensor.dims_[i]));
            }
        } else {
            for (const auto dim : tensor.dims_) {
                RETURN_IF_ERROR(dims.AppendInt(dim));
            }
        }

        RETURN_IF_ERROR(io.Add("dims", std::move(dims)));
        RETURN_IF_ERROR(ios.Append(std::move(io)));
    }
    if (found_ios) {
        existing_ios.Swap(ios);
    } else {
        ModelConfig().Add(key, std::move(ios));
    }

    return nullptr;
}

bool ModelState::CheckDynamicBatch()
{
    bool can_support_batching = true;
    ModelMode modelmode = GetModelNode();
    if (modelmode == ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE ||
        modelmode == ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM ||
        modelmode == ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME ||
        modelmode ==
            ModelMode::
                NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE) {  // 2 NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE 3 NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM
        LOG_MESSAGE(
            TRITONSERVER_LOG_VERBOSE,
            (std::string("can_dynamic_batching: ") + std::to_string(static_cast<int>(can_dynamic_batching))).c_str());
        can_dynamic_batching = false;
        return false;
    }
    for (const auto &tensor : input_onnx_tensor_) {
        const auto &dims = tensor.dims_;
        if ((dims.size() == 0) || (dims[0] != -1)) {
            can_support_batching = false;
        }
    }
    for (const auto &tensor : output_onnx_tensor_) {
        const auto &dims = tensor.dims_;
        if ((dims.size() == 0) || (dims[0] != -1)) {
            can_support_batching = false;
        }
    }
    // 设置flag
    can_dynamic_batching = can_support_batching;
    LOG_MESSAGE(
        TRITONSERVER_LOG_VERBOSE,
        (std::string("can_dynamic_batching: ") + std::to_string(static_cast<int>(can_dynamic_batching))).c_str());
    return can_support_batching;
}
}