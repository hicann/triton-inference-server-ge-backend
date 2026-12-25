/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */
#include <cctype>

#include "inference.h"
#include "output_layout.h"
#include "output_size.h"
#include "shape_policy.h"
#include "utils.h"

#include <limits>

using namespace std;
namespace triton {
namespace backend {
namespace npu_ge {

#define TYPE_32_BYTE 4
#define TYPE_64_BYTE 8
#define TYPE_16_BYTE 2
#define TYPE_8_BYTE 1
#define BYTE_PTR char *

#define PRIORITY_HIGH 2
#define PRIORITY_MID 1
#define PRIORITY_LOW 0
#define OPERATOR_PAIR 2

// 初始化类型映射
void Inference::InitTypeMappings()
{
    size_by_type_ = {{TRITONSERVER_TYPE_BOOL, TYPE_8_BYTE},    {TRITONSERVER_TYPE_UINT8, TYPE_8_BYTE},
                     {TRITONSERVER_TYPE_UINT16, TYPE_16_BYTE}, {TRITONSERVER_TYPE_UINT32, TYPE_32_BYTE},
                     {TRITONSERVER_TYPE_UINT64, TYPE_64_BYTE}, {TRITONSERVER_TYPE_INT8, TYPE_8_BYTE},
                     {TRITONSERVER_TYPE_INT16, TYPE_16_BYTE},  {TRITONSERVER_TYPE_INT32, TYPE_32_BYTE},
                     {TRITONSERVER_TYPE_INT64, TYPE_64_BYTE},  {TRITONSERVER_TYPE_FP16, TYPE_16_BYTE},
                     {TRITONSERVER_TYPE_FP32, TYPE_32_BYTE},   {TRITONSERVER_TYPE_FP64, TYPE_64_BYTE},
                     {TRITONSERVER_TYPE_BYTES, TYPE_8_BYTE},   {TRITONSERVER_TYPE_BF16, TYPE_16_BYTE}};

    ge_data_trans_ = {{TRITONSERVER_TYPE_BOOL, ge::DT_BOOL},     {TRITONSERVER_TYPE_UINT8, ge::DT_UINT8},
                      {TRITONSERVER_TYPE_UINT16, ge::DT_UINT16}, {TRITONSERVER_TYPE_UINT32, ge::DT_UINT32},
                      {TRITONSERVER_TYPE_UINT64, ge::DT_UINT64}, {TRITONSERVER_TYPE_INT8, ge::DT_INT8},
                      {TRITONSERVER_TYPE_INT16, ge::DT_INT16},   {TRITONSERVER_TYPE_INT32, ge::DT_INT32},
                      {TRITONSERVER_TYPE_INT64, ge::DT_INT64},   {TRITONSERVER_TYPE_FP16, ge::DT_FLOAT16},
                      {TRITONSERVER_TYPE_FP32, ge::DT_FLOAT},    {TRITONSERVER_TYPE_BYTES, ge::DT_STRING},
                      {TRITONSERVER_TYPE_BF16, ge::DT_BF16}};
}

void Inference::PrintModelTensorInfo(const std::vector<ModelTensorInfo> &tensor_info)
{
    for (size_t j = 0; j < tensor_info.size(); j++) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("name ") + tensor_info[j].name_).c_str());
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("dtype_ ") + to_string(static_cast<int>(tensor_info[j].dtype_))).c_str());
        for (size_t i = 0; i < tensor_info[j].tensor_dims_.size(); i++) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("dim") + to_string(static_cast<int>(i)) + " " +
                                                   to_string(static_cast<int>(tensor_info[j].tensor_dims_[i])))
                                                      .c_str());
        }
    }
}

void Inference::SetTensorInfo(ModelState *model_state_)
{
    input_tensor_info_.clear();
    output_tensor_info_.clear();
    vector<int64_t> &preferBatch = model_state_->GetDynamicmode().preferred_batch_sizes;
    int input_num = model_state_->GetInputCount();
    int output_num = model_state_->GetOutputCount();
    for (int i = 0; i < input_num; i++) {
        auto tensor = model_state_->GetInputClientTensors()[i];
        ModelTensorInfo modelTensorInfo;
        modelTensorInfo.name_ = tensor.name_;
        modelTensorInfo.dtype_ = tensor.dtype_;
        if (preferBatch.size() > 0 && (model_state_->GetModelNode() == ModelState::ModelMode::MAX_BATCH)) {
            modelTensorInfo.tensor_dims_ = tensor.dims_;
        }
        input_tensor_info_.push_back(modelTensorInfo);
    }
    for (int i = 0; i < output_num; i++) {
        auto tensor = model_state_->GetOutputClientTensors()[i];
        ModelTensorInfo modelTensorInfo;
        modelTensorInfo.name_ = tensor.name_;
        modelTensorInfo.dtype_ = tensor.dtype_;
        output_tensor_info_.push_back(modelTensorInfo);
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("ModelTensorInfo: ")).c_str());
    PrintModelTensorInfo(input_tensor_info_);
    PrintModelTensorInfo(output_tensor_info_);
}

int Inference::GetTotalBatch(const std::vector<int> &batch_result)
{
    int batch_total = 0;
    for (auto &batch : batch_result) {
        batch_total += batch;
    }
    return batch_total;
}

Inference::Inference(ModelState *model_state, TRITONBACKEND_ModelInstance *model_instance)
{
    InitTypeMappings();
    model_state_ = model_state;
    model_instance_ = model_instance;
    SetTensorInfo(model_state_);
}

int Inference::GetValueByKey(size_t key) const
{
    auto it = size_by_type_.find(key);
    if (it != size_by_type_.end()) {
        return it->second;
    } else {
        std::cerr << "键 " << key << " 不存在" << std::endl;
        return RET_ERR;
    }
}

int Inference::Start()
{
    if (model_state_ == nullptr) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, (std::string("modelState_ == nullptr Start fail")).c_str());
        return RET_ERR;
    }
    if (status_ == Scheduler::Status::RUNNING) {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("Dynamicmode param already set up")).c_str());
        return RET_OK;
    }

    int64_t delaytime = model_state_->GetDynamicmode().max_queue_delay_microseconds_;
    timeout_ = std::chrono::microseconds(delaytime);

    LOG_MESSAGE(TRITONSERVER_LOG_INFO, (std::string("timeout_ ") + std::to_string(delaytime)).c_str());

    vector<int64_t> &preferBatch = model_state_->GetDynamicmode().preferred_batch_sizes;
    for (size_t i = 0; i < preferBatch.size(); i++) {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                    (std::string("preferBatch") + std::to_string(i) + " " + std::to_string(preferBatch[i])).c_str());
    }

    status_ = Scheduler::Status::RUNNING;
    return RET_OK;
}

// 组合批次后计算分配
void Inference::CalculateCombineBatchDistribution(std::vector<int> &input_offset,
                                                  const std::vector<int> &batch_combine)
{
    input_offset.push_back(0);
    for (size_t i = 1; i < batch_combine.size(); ++i) {
        int temp = input_offset.back() + batch_combine[i - 1];
        input_offset.push_back(temp);
    }
}

bool Inference::CanCombine(ModelState *model_state)
{
    return model_state->GetDynamicmode().preferred_batch_sizes.size() > 0 &&
           model_state->GetModelNode() == ModelState::ModelMode::MAX_BATCH && model_state->GetInToOutMap().size() == 0;
}

// 获取执行批次参数
void Inference::GetExecutionBatchParams(int batch, int &exec_batch, int &cycle_count)
{
    if (model_state_->GetGeStaticMode()) {
        if (model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL ||
            model_state_->GetDynamicBatchSupport()) {
            exec_batch = 1;
            cycle_count = batch;
        } else {
            exec_batch = batch;
            cycle_count = 1;
        }
    } else {
        exec_batch = batch;
        cycle_count = 1;
    }
}

ge::DataType Inference::TransToGeData(size_t key) const
{
    auto it = ge_data_trans_.find(key);
    if (it != ge_data_trans_.end()) {
        return it->second;
    } else {
        std::cerr << "键 " << key << " 不存在" << std::endl;
        return ge::DT_MAX;
    }
}

void Inference::FreeDevResources(std::vector<void *> &dev_buffer_)
{
    for (size_t i = 0; i < dev_buffer_.size(); i++) {
        aclrtFree(dev_buffer_[i]);
    }
    dev_buffer_.clear();
}

// 等待所有线程完成
void Inference::JoinAllThreads(std::vector<std::thread> &threads)
{
    for (auto &thread : threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
}

// 计算批次分配
void Inference::CalculateBatchDistribution(int batch_total, size_t instance_count, std::vector<int> &instance_offset,
                                           std::vector<int> &batch_result)
{
    output_layout::BatchDistribution distribution = output_layout::DistributeBatch(batch_total, instance_count);
    if (!distribution.ok) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, (std::string("batch distribution failed: ") + distribution.error).c_str());
        instance_offset.assign(instance_count, 0);
        batch_result.assign(instance_count, 0);
        return;
    }

    instance_offset = distribution.offsets;
    batch_result = distribution.batches;
}

int Inference::AllocateSingleMemoryV2(ModelState *model_state, size_t j, std::vector<void *> &indev_buffer_,
                                      std::vector<int> &indev_line_size_, const int64_t *shape, uint32_t dims_count,
                                      uint64_t buffer_size)
{
    // 申请dev侧内存，输入数据由调用方按buffer片段顺序复制。
    aclError acl_ret;
    int element_size = GetValueByKey(model_state->GetInputClientTensors()[j].dtype_);
    if (element_size <= 0 || (dims_count > 0 && shape == nullptr) ||
        buffer_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return RET_ERR;
    }

    uint64_t per_buffer_size = static_cast<uint64_t>(element_size);
    vector<int64_t> v1;
    for (size_t i = 0; i < dims_count; i++) {
        if (shape[i] < 0) {
            return RET_ERR;
        }
        v1.push_back(shape[i]);
    }
    input_tensor_info_[j].tensor_dims_ = v1;

    int index = 1;
    ModelState::ModelMode modelmode = model_state_->GetModelNode();
    if (modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME ||
        modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE) {
        index = 0;
    }
    for (size_t k = index; k < dims_count; k++) {
        if (shape[k] != 0 && per_buffer_size > std::numeric_limits<uint64_t>::max() /
                                                    static_cast<uint64_t>(shape[k])) {
            return RET_ERR;
        }
        per_buffer_size *= static_cast<uint64_t>(shape[k]);
    }
    if (per_buffer_size > static_cast<uint64_t>(INT_MAX)) {
        return RET_ERR;
    }

    void *indev_buffer = nullptr;
    acl_ret = aclrtMalloc(&indev_buffer, static_cast<size_t>(buffer_size), ACL_MEM_MALLOC_NORMAL_ONLY);
    if (acl_ret != ACL_ERROR_NONE) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("malloc dev buffer failed, ret is:") + std::to_string(acl_ret)).c_str());
        return RET_ERR;
    }
    indev_buffer_.push_back(indev_buffer);
    indev_line_size_.push_back(static_cast<int>(per_buffer_size));
    return RET_OK;
}

int Inference::ProcessRequestInputsV2(TRITONBACKEND_Request *request, size_t request_index,
                                      const std::vector<int> &batch_result, std::vector<void *> &indev_buffer_,
                                      std::vector<int> &indev_line_size_, const std::vector<int> &input_offset)
{  // 得到每个张量 每行的大小 默认维度0是批次
    aclError acl_ret;
    for (size_t j = 0; j < model_state_->GetInputCount(); j++) {
        TRITONBACKEND_Input *input;
        TRITONBACKEND_RequestInput(request, model_state_->GetInputClientTensors()[j].name_.c_str(), &input);
        TRITONSERVER_DataType datatype;
        const int64_t *shape;
        uint32_t dims_count;
        const char *input_name;
        uint64_t reported_byte_size;
        uint32_t buffer_count;
        TRITONSERVER_Error *error = TRITONBACKEND_InputProperties(input, &input_name, &datatype, &shape, &dims_count,
                                                                  &reported_byte_size, &buffer_count);
        if (error != nullptr) {
            TRITONSERVER_ErrorDelete(error);
            return RET_ERR;
        }
        if (datatype != static_cast<TRITONSERVER_DataType>(model_state_->GetInputClientTensors()[j].dtype_) ||
            (dims_count > 0 && shape == nullptr)) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "input datatype or shape does not match model metadata");
            return RET_ERR;
        }

        int element_size = GetValueByKey(datatype);
        if (element_size <= 0) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "unsupported input datatype");
            return RET_ERR;
        }
        uint64_t expected_byte_size = reported_byte_size;
        if (datatype != TRITONSERVER_TYPE_BYTES) {
            expected_byte_size = static_cast<uint64_t>(element_size);
            for (uint32_t dim = 0; dim < dims_count; ++dim) {
                if (shape[dim] < 0 ||
                    (shape[dim] != 0 && expected_byte_size > std::numeric_limits<uint64_t>::max() /
                                                                   static_cast<uint64_t>(shape[dim]))) {
                    LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "input shape byte size overflows");
                    return RET_ERR;
                }
                expected_byte_size *= static_cast<uint64_t>(shape[dim]);
            }
        }

        struct InputBufferSegment {
            const void *buffer;
            uint64_t byte_size;
            TRITONSERVER_MemoryType memory_type;
            int64_t memory_type_id;
        };
        vector<InputBufferSegment> input_buffers;
        input_buffers.reserve(buffer_count);
        uint64_t total_buffer_size = 0;
        for (uint32_t buffer_index = 0; buffer_index < buffer_count; ++buffer_index) {
            InputBufferSegment segment{};
            segment.memory_type = TRITONSERVER_MEMORY_CPU;
            segment.memory_type_id = 0;
            error = TRITONBACKEND_InputBuffer(input, buffer_index, &segment.buffer, &segment.byte_size,
                                              &segment.memory_type, &segment.memory_type_id);
            if (error != nullptr) {
                TRITONSERVER_ErrorDelete(error);
                return RET_ERR;
            }
            if ((segment.byte_size > 0 && segment.buffer == nullptr) ||
                segment.byte_size > expected_byte_size - total_buffer_size) {
                LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "input buffer fragments exceed the tensor byte size");
                return RET_ERR;
            }
            if (segment.memory_type != TRITONSERVER_MEMORY_CPU &&
                segment.memory_type != TRITONSERVER_MEMORY_CPU_PINNED) {
                LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "input buffer memory type is not host accessible");
                return RET_ERR;
            }
            total_buffer_size += segment.byte_size;
            input_buffers.push_back(segment);
        }
        if (total_buffer_size != reported_byte_size || total_buffer_size != expected_byte_size) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "input buffer size does not match tensor shape and datatype");
            return RET_ERR;
        }

        void *destination = nullptr;
        if (CanCombine(model_state_)) {
            if (j >= indev_buffer_.size() || j >= indev_line_size_.size() ||
                request_index >= batch_result.size() || request_index >= input_offset.size() ||
                indev_line_size_[j] <= 0 || batch_result[request_index] < 0 || input_offset[request_index] < 0) {
                LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                            "input shape does not match the combined batch slice");
                return RET_ERR;
            }
            uint64_t line_size = static_cast<uint64_t>(indev_line_size_[j]);
            if (static_cast<uint64_t>(batch_result[request_index]) >
                    std::numeric_limits<uint64_t>::max() / line_size ||
                static_cast<uint64_t>(batch_result[request_index]) * line_size != expected_byte_size) {
                LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "input shape does not match the combined batch slice");
                return RET_ERR;
            }
            uint64_t total_batch = 0;
            for (int batch_size : batch_result) {
                if (batch_size < 0 || static_cast<uint64_t>(batch_size) >
                                          std::numeric_limits<uint64_t>::max() - total_batch) {
                    return RET_ERR;
                }
                total_batch += static_cast<uint64_t>(batch_size);
            }
            if (total_batch > std::numeric_limits<uint64_t>::max() / line_size ||
                static_cast<uint64_t>(input_offset[request_index]) >
                    std::numeric_limits<uint64_t>::max() / line_size) {
                return RET_ERR;
            }
            uint64_t capacity = total_batch * line_size;
            uint64_t offset = static_cast<uint64_t>(input_offset[request_index]) * line_size;
            if (indev_buffer_[j] == nullptr || offset > capacity || expected_byte_size > capacity - offset) {
                LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "combined input slice exceeds the allocated buffer");
                return RET_ERR;
            }
            destination = static_cast<char *>(indev_buffer_[j]) + offset;
        } else {
            CHECK_RET_ERR(AllocateSingleMemoryV2(model_state_, j, indev_buffer_, indev_line_size_, shape, dims_count,
                                                 expected_byte_size));
            destination = indev_buffer_.back();
        }

        uint64_t copied_size = 0;
        for (const auto &segment : input_buffers) {
            if (segment.byte_size == 0) {
                continue;
            }
            if (segment.memory_type != TRITONSERVER_MEMORY_CPU &&
                segment.memory_type != TRITONSERVER_MEMORY_CPU_PINNED) {
                LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "input buffer memory type is not host accessible");
                return RET_ERR;
            }
            acl_ret = aclrtMemcpy(static_cast<char *>(destination) + copied_size,
                                  static_cast<size_t>(expected_byte_size - copied_size), segment.buffer,
                                  static_cast<size_t>(segment.byte_size), ACL_MEMCPY_HOST_TO_DEVICE);
            if (acl_ret != ACL_SUCCESS) {
                LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                            (std::string("aclrtMemcpy is failed, ret code is ") + std::to_string(acl_ret)).c_str());
                return RET_ERR;
            }
            copied_size += segment.byte_size;
        }
    }
    return RET_OK;
}

int Inference::ProcessInputBuffersV2(const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                                     const std::vector<int> &batch_result, std::vector<int> &input_offset,
                                     std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_)
{
    for (size_t i = 0; i < batch_tasks.size(); i++) {
        TRITONBACKEND_Request *request = batch_tasks[i];
        CHECK_RET_ERR(ProcessRequestInputsV2(request, i, batch_result, indev_buffer_, indev_line_size_, input_offset));
    }
    return RET_OK;
}

int Inference::AllocateCombinedMemoryV2(ModelState *model_state, std::vector<void *> &indev_buffer_,
                                        std::vector<int> &indev_line_size_, int batch_total)
{
    aclError acl_ret;
    for (size_t i = 0; i < model_state->GetInputCount(); i++) {
        size_t sample_element_size = GetValueByKey(model_state->GetInputClientTensors()[i].dtype_);  // 单个元素大小
        int64_t total_out_size = static_cast<int64_t>(sample_element_size);
        int per_buffer_size = sample_element_size;
        if (input_tensor_info_[i].tensor_dims_.size() == 0) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("input_tensor_info_[i].tensor_dims_.size() is: empty")).c_str());
            return RET_ERR;
        }
        vector<int64_t> &dims_in = input_tensor_info_[i].tensor_dims_;
        total_out_size *= batch_total;
        for (size_t k = 0; k < dims_in.size(); k++) {
            total_out_size *= dims_in[k];
            per_buffer_size *= dims_in[k];
        }
        void *indev_buffer = nullptr;
        acl_ret = aclrtMalloc(&indev_buffer, total_out_size, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (acl_ret != ACL_ERROR_NONE) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("malloc dev buffer failed, ret is:") + std::to_string(acl_ret)).c_str());
            return RET_ERR;
        }
        indev_buffer_.push_back(indev_buffer);
        indev_line_size_.push_back(per_buffer_size);
    }
    return RET_OK;
}

int Inference::ExtractCombineInputInfoV2(int batch_total, const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                                         const std::vector<int> &batch_result, std::vector<int> &input_offset,
                                         std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_)
{
    // 计算每个请求的起始复制位置
    CalculateCombineBatchDistribution(input_offset, batch_result);
    if (CanCombine(model_state_)) {
        CHECK_RET_ERR(AllocateCombinedMemoryV2(model_state_, indev_buffer_, indev_line_size_, batch_total));
    }
    return ProcessInputBuffersV2(batch_tasks, batch_result, input_offset, indev_buffer_, indev_line_size_);
}

// 准备输出缓冲区
int Inference::PrepareOutputBuffersV2(std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outsize,
                                      std::vector<int64_t> &outhost_line_size_, int batch_total)
{
    aclError acl_ret;

    if (InitRuntimeOutputFlags(batch_total) != RET_OK) {
        return RET_ERR;
    }

    for (size_t j = 0; j < model_state_->GetOutputCount(); j++) {
        if (NeedsRuntimeOutputShape(j)) {
            // 形状未知，先占位；真正的字节数和形状在执行后由 ResolveRuntimeOutputShape 填
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                        (std::string("output ") + std::to_string(j) + " shape resolved after execution").c_str());
            outhost_buffer_.push_back(nullptr);
            outsize.push_back(0);
            outhost_line_size_.push_back(0);
            continue;
        }
        size_t sample_element_size = GetValueByKey(model_state_->GetOutputClientTensors()[j].dtype_);
        vector<int64_t> dims_out = output_tensor_info_[j].tensor_dims_;
        const bool include_batch = model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL ||
                                   model_state_->GetDynamicBatchSupport();
        if (include_batch) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("use batch_total: ") + to_string(batch_total)).c_str());
        }
        int index = 0;
        ModelState::ModelMode modelmode = model_state_->GetModelNode();
        if (modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE ||
            modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM) {
            index = 1;
        }
        int64_t total_out_size = 0;
        int64_t per_buffer_size = 0;
        if (!CalculateOutputByteSizes(sample_element_size, dims_out, include_batch, batch_total,
                                      static_cast<size_t>(index), total_out_size, per_buffer_size)) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "output byte size is invalid or exceeds int64 range");
            return RET_ERR;
        }
        for (auto dim : dims_out) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("out dim: ") + to_string(dim)).c_str());
        }

        void *outhost_buffer = nullptr;
        acl_ret = aclrtMallocHost(&outhost_buffer, total_out_size);
        if (acl_ret != ACL_SUCCESS) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("malloc dev buffer failed, ret is:") + std::to_string(acl_ret)).c_str());
            return RET_ERR;
        }
        outhost_buffer_.push_back(outhost_buffer);
        outsize.push_back(total_out_size);
        outhost_line_size_.push_back(per_buffer_size);
    }
    return RET_OK;
}

void Inference::FreeHostResourcesV2(std::vector<void *> &outhost_buffer_)
{
    for (size_t i = 0; i < outhost_buffer_.size(); i++) {
        aclrtFreeHost(outhost_buffer_[i]);
    }
    outhost_buffer_.clear();

    std::lock_guard<std::mutex> lock(runtime_output_mutex_);
    for (auto &layout : runtime_layout_) {
        layout.host_capacity = 0;
    }
}

// 构建输入张量
// 决定从配置的哪一维开始拼形状：批处理模型要跳过 config 里的 0 轴，非批处理模型保留全部维
int Inference::ResolveInputDimsStart() const
{
    ModelState::ModelMode modelmode = model_state_->GetModelNode();
    if (modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE ||
        modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NOT_NEGATIVE_ONE_HAVE_UNKNOW_DIM ||
        modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME ||
        modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE) {
        return 0;
    }
    // 批处理且配了 preferred_batch_sizes 时，输入维度按配置文件走
    const std::vector<int64_t> &prefer_batch = model_state_->GetDynamicmode().preferred_batch_sizes;
    if (!prefer_batch.empty() && modelmode == ModelState::ModelMode::MAX_BATCH) {
        return 0;
    }
    return 1;
}

// 给输入张量准备 device buffer：带档位的 OM 与 one-batch 循环需要独立 buffer，其余复用合并缓冲
int Inference::AllocateInputDevBuffer(size_t input_index, int exec_batch, bool om_gear, int cycle_count,
                                      int instance_offset, std::vector<void *> &indev_buffer_,
                                      std::vector<int> &indev_line_size_, std::vector<void *> &oneBtachDev,
                                      void *&dev_buffer)
{
    if (!om_gear && !(exec_batch == 1 && cycle_count > 1)) {
        dev_buffer = (void *)((BYTE_PTR)indev_buffer_[input_index] + instance_offset * indev_line_size_[input_index]);
        return RET_OK;
    }

    // 带档位时 ACL 按最大档看待这块 buffer（BindOmGearDataset 上报的也是最大档字节数），
    // 分配必须跟上，否则 batch 小于最大档时会越界。数据仍然只填 exec_batch 份。
    int64_t alloc_batch = exec_batch;
    if (om_gear) {
        const uint64_t max_gear = model_state_->GetOmMaxBatchGear();
        if (max_gear > static_cast<uint64_t>(exec_batch)) {
            alloc_batch = static_cast<int64_t>(max_gear);
        }
    }
    const int64_t buffer_size = alloc_batch * indev_line_size_[input_index];
    aclError acl_ret = aclrtMalloc(&dev_buffer, static_cast<size_t>(buffer_size), ACL_MEM_MALLOC_NORMAL_ONLY);
    if (acl_ret != ACL_ERROR_NONE) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("malloc dev buffer failed, ret is:") + std::to_string(acl_ret)).c_str());
        return RET_ERR;
    }
    oneBtachDev.push_back(dev_buffer);
    return RET_OK;
}

int Inference::BuildInputTensorV2(size_t input_index, int exec_batch, std::vector<void *> &indev_buffer_,
                                  gert::Tensor &tensor, int cycle_count, int instance_offset,
                                  std::vector<int> &indev_line_size_, std::vector<void *> &oneBtachDev)
{
    std::initializer_list<int64_t> origin_shape_list;
    std::initializer_list<int64_t> storage_shape_list;
    gert::StorageShape input_shape(origin_shape_list, storage_shape_list);
    gert::Shape &origin_shape = input_shape.MutableOriginShape();
    gert::Shape &storage_shape = input_shape.MutableStorageShape();

    if (model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL || model_state_->GetDynamicBatchSupport()) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("input exec_batch append dim is ") + std::to_string(exec_batch)).c_str());
        origin_shape.AppendDim(exec_batch);
        storage_shape.AppendDim(exec_batch);
    }
    const std::vector<int64_t> &config_dims = input_tensor_info_[input_index].tensor_dims_;
    for (size_t i = static_cast<size_t>(ResolveInputDimsStart()); i < config_dims.size(); i++) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("input append dim is ") + std::to_string(config_dims[i])).c_str());
        origin_shape.AppendDim(config_dims[i]);
        storage_shape.AppendDim(config_dims[i]);
    }

    const size_t client_dtype = model_state_->GetInputClientTensors()[input_index].dtype_;
    ge::DataType input_dtype = TransToGeData(client_dtype);
    if (input_dtype == ge::DT_MAX) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("TransToGeData failed, ret is:") + std::to_string(client_dtype)).c_str());
        return RET_ERR;
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                (std::string("set input_dtype is ") + std::to_string(static_cast<int>(input_dtype))).c_str());

    // 带动态档位的 OM 必须用独立 buffer：设档位会覆写 buffer 头部，若直接指向 indev_buffer_
    // 就会把唯一一份输入数据改掉。独立 buffer 可以在设完档位后再从 indev_buffer_ 拷数据。
    const bool om_gear = (model_state_->GetModelType() == ModelState::ModelType::OM &&
                          model_state_->HasOmDynamicGear());
    void *dev_buffer = nullptr;
    if (AllocateInputDevBuffer(input_index, exec_batch, om_gear, cycle_count, instance_offset, indev_buffer_,
                               indev_line_size_, oneBtachDev, dev_buffer) != RET_OK) {
        return RET_ERR;
    }

    gert::StorageFormat input_format(ge::FORMAT_ND, ge::FORMAT_ND, {});
    tensor = {input_shape, input_format, gert::kOnDeviceHbm, input_dtype, dev_buffer};
    return RET_OK;
}

// 准备输入张量
int Inference::PrepareInputTensorsV2(std::vector<int> &indev_line_size_, int exec_batch, int instance_index,
                                     int instance_offset, std::vector<void *> &indev_buffer_,
                                     std::vector<gert::Tensor> &inputs, int cycle_count,
                                     std::vector<void *> &oneBtachDev)
{
    inputs.resize(model_state_->GetInputCount());

    for (size_t j = 0; j < model_state_->GetInputCount(); j++) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("current instance_index") + std::to_string(instance_index) +
                                               " : " + std::to_string(exec_batch))
                                                  .c_str());

        // 构建输入张量
        if (BuildInputTensorV2(j, exec_batch, indev_buffer_, inputs[j], cycle_count, instance_offset,
                               indev_line_size_, oneBtachDev) != RET_OK) {
            return RET_ERR;
        }
    }
    return RET_OK;
}

// one batch 场景下按 cycle 把本实例分片从 dev 侧复制到输入张量的 dev 缓冲
int Inference::CopyOneBatchInputsV2(std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                    std::vector<gert::Tensor> &inputs, int exec_batch, int offset)
{
    for (size_t j = 0; j < model_state_->GetInputCount(); j++) {
        int buffer_size = exec_batch * indev_line_size_[j];
        void *src_ptr = (void *)((BYTE_PTR)indev_buffer_[j] + offset * indev_line_size_[j]);
        aclError acl_ret =
            aclrtMemcpy(inputs[j].GetAddr(), buffer_size, src_ptr, buffer_size, ACL_MEMCPY_DEVICE_TO_DEVICE);
        if (acl_ret != ACL_SUCCESS) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("aclrtMemcpy is failed, ret code is ") + std::to_string(acl_ret)).c_str());
            return RET_ERR;
        }
    }
    return RET_OK;
}

// OM 离线模型执行：把 gert::Tensor 的 device 地址包成 ACL dataset 交给 aclmdlExecuteAsync。
// 与 GE 路径的区别只在校验/执行入口，输入输出内存布局完全一致（都是 device 上的连续缓冲）。
// 建 dataset 并把 batch 档位设进去。此时输入 buffer 还是空的：调用方必须在
// 这里成功之后再往 buffer 填数据，否则 aclmdlSetDynamicBatchSize 会把刚拷进去的
// 头部数据覆写掉（实测前 8 字节被清零）。
// 把输入输出张量的 device 地址包成 ACL dataset
void Inference::BuildOmIoDatasets(OmGearDataset &dataset, std::vector<gert::Tensor> &inputs,
                                  std::vector<gert::Tensor> &outputs)
{
    for (size_t i = 0; i < inputs.size(); i++) {
        // 带档位时 buffer 是按最大档分配的，dataBuffer 也要报最大档的字节数
        int64_t bytes = model_state_->GetOmInputMaxBytes(i);
        if (bytes <= 0) {
            bytes = static_cast<int64_t>(inputs[i].GetSize());
        }
        aclDataBuffer *buffer = aclCreateDataBuffer(inputs[i].GetAddr(), bytes);
        aclmdlAddDatasetBuffer(dataset.in_dataset, buffer);
        dataset.buffers.push_back(buffer);
    }
    for (size_t j = 0; j < outputs.size(); j++) {
        int64_t bytes = model_state_->GetOmOutputMaxBytes(j);
        if (bytes <= 0) {
            bytes = static_cast<int64_t>(outputs[j].GetSize());
        }
        aclDataBuffer *buffer = aclCreateDataBuffer(outputs[j].GetAddr(), bytes);
        aclmdlAddDatasetBuffer(dataset.out_dataset, buffer);
        dataset.buffers.push_back(buffer);
    }
}

// 补上档位输入并设置本次执行的 batch。必须在拷入数据之前调用：
// aclmdlSetDynamicBatchSize 会覆写输入 buffer 的头部。
int Inference::SetOmGearInput(Scheduler::Instance *instance, int exec_batch, OmGearDataset &dataset)
{
    const int64_t gear_bytes = model_state_->GetOmShapeInputBytes();
    if (gear_bytes > 0) {
        aclError malloc_ret = aclrtMalloc(&dataset.gear_dev, gear_bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (malloc_ret != ACL_SUCCESS) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("malloc om gear buffer failed, ret is: ") +
                         std::to_string(static_cast<int>(malloc_ret)))
                            .c_str());
            return RET_ERR;
        }
        // 档位输入要求是有效值：先清零，再由 aclmdlSetDynamicBatchSize 填入选定档位
        aclrtMemset(dataset.gear_dev, gear_bytes, 0, gear_bytes);
        dataset.gear_buf = aclCreateDataBuffer(dataset.gear_dev, gear_bytes);
        aclmdlAddDatasetBuffer(dataset.in_dataset, dataset.gear_buf);
    }

    aclError gear_ret = aclmdlSetDynamicBatchSize(instance->om_model_id, dataset.in_dataset,
                                                  model_state_->GetOmGearInputIndex(),
                                                  static_cast<uint64_t>(exec_batch));
    if (gear_ret == ACL_SUCCESS) {
        return RET_OK;
    }
    std::string gears;
    for (const auto gear : model_state_->GetOmBatchGears()) {
        gears += std::to_string(gear) + " ";
    }
    LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                (std::string("aclmdlSetDynamicBatchSize failed for batch ") + std::to_string(exec_batch) + ", ret " +
                 std::to_string(gear_ret) + "; the om only accepts batches: " + gears)
                    .c_str());
    return RET_ERR;
}

// 建 dataset 并把 batch 档位设进去。此时输入 buffer 还是空的：调用方必须在
// 这里成功之后再往 buffer 填数据，否则 aclmdlSetDynamicBatchSize 会把刚拷进去的
// 头部数据覆写掉（实测前 8 字节被清零）。
int Inference::BindOmGearDataset(Scheduler::Instance *instance, std::vector<gert::Tensor> &inputs,
                                 std::vector<gert::Tensor> &outputs, int exec_batch, OmGearDataset &dataset)
{
    dataset.in_dataset = aclmdlCreateDataset();
    dataset.out_dataset = aclmdlCreateDataset();
    BuildOmIoDatasets(dataset, inputs, outputs);

    // 静态 OM（无档位）到这里就够了，dataset 建好即可直接执行
    if (!model_state_->HasOmDynamicGear()) {
        return RET_OK;
    }
    return SetOmGearInput(instance, exec_batch, dataset);
}

int Inference::ExecuteOmDataset(Scheduler::Instance *instance, OmGearDataset &dataset)
{
    aclError acl_ret =
        aclmdlExecuteAsync(instance->om_model_id, dataset.in_dataset, dataset.out_dataset, instance->stream);
    if (acl_ret == ACL_SUCCESS) {
        acl_ret = aclrtSynchronizeStream(instance->stream);
    }
    if (acl_ret != ACL_SUCCESS) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("aclmdlExecuteAsync failed, ret code is ") + std::to_string(acl_ret)).c_str());
        return RET_ERR;
    }
    SET_TIMESTAMP(instance->compute_end_ns);
    return RET_OK;
}

void Inference::ReleaseOmGearDataset(OmGearDataset &dataset)
{
    if (dataset.gear_buf != nullptr) {
        aclDestroyDataBuffer(dataset.gear_buf);
        dataset.gear_buf = nullptr;
    }
    if (dataset.gear_dev != nullptr) {
        aclrtFree(dataset.gear_dev);
        dataset.gear_dev = nullptr;
    }
    for (auto *buffer : dataset.buffers) {
        aclDestroyDataBuffer(buffer);
    }
    dataset.buffers.clear();
    if (dataset.in_dataset != nullptr) {
        aclmdlDestroyDataset(dataset.in_dataset);
        dataset.in_dataset = nullptr;
    }
    if (dataset.out_dataset != nullptr) {
        aclmdlDestroyDataset(dataset.out_dataset);
        dataset.out_dataset = nullptr;
    }
}

// 静态 OM（不带档位）的执行入口：建 dataset、执行、清理一气做完。
// 带档位的 OM 不走这里，由 ExecuteInferenceCycleV2 走 Bind/Copy/Execute/Release 四步。
int Inference::ExecuteOmGraphAndSync(Scheduler::Instance *instance, std::vector<gert::Tensor> &inputs,
                                     std::vector<gert::Tensor> &outputs)
{
    if (model_state_->HasOmDynamicGear()) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    "dynamic gear om must be executed through BindOmGearDataset, not this path");
        return RET_ERR;
    }

    OmGearDataset dataset;
    int ret = BindOmGearDataset(instance, inputs, outputs, 1, dataset);
    if (ret == RET_OK) {
        ret = ExecuteOmDataset(instance, dataset);
    }
    ReleaseOmGearDataset(dataset);
    return ret;
}

int Inference::ExecuteGraphAndSyncV2(Scheduler::Instance *instance, std::vector<gert::Tensor> &inputs,
                                     std::vector<gert::Tensor> &outputs)
{
    // OM 走 ACL mdl 路径；其余走 GE Session
    if (instance->om_model_id != 0) {
        return ExecuteOmGraphAndSync(instance, inputs, outputs);
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "start infer!: ");
    ge::Status ret = instance->session->ExecuteGraphWithStreamAsync(instance->index, instance->stream, inputs, outputs);
    if (ret != RET_OK) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("execute model failed, ret is: ") + std::to_string(ret)).c_str());
        return RET_ERR;
    }
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("aclrtSynchronizeStream: ")).c_str());
    aclError acl_ret = aclrtSynchronizeStream(instance->stream);
    if (acl_ret != ACL_SUCCESS) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("aclrtSynchronizeStream is failed, ret code is ") + std::to_string(acl_ret)).c_str());
        return RET_ERR;
    }
    // 记录本实例的“计算结束”时刻：此时 GE 执行已完成，输出回拷尚未开始
    SET_TIMESTAMP(instance->compute_end_ns);
    return RET_OK;
}

// 把本次周期的输出从 dev 侧复制回主机缓冲的本实例分片
int Inference::CopyOutputsToHostV2(std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                                   std::vector<gert::Tensor> &outputs, int exec_batch, int offset)
{
    for (size_t j = 0; j < model_state_->GetOutputCount(); j++) {
        int64_t total_out_size = 0;
        if (NeedsRuntimeOutputShape(j)) {
            // 形状运行期才知道：每个 item 的大小可能不同，按 item 记账、扩容并回拷，
            // 这三步在 ResolveRuntimeOutputShape 内部同一把锁内完成（多实例会并发进入）。
            if (ResolveRuntimeOutputShape(j, outputs[j], exec_batch, offset, outhost_buffer_[j]) != RET_OK) {
                return RET_ERR;
            }
            continue;
        }

        int64_t byte_offset = 0;
        if (!CheckedMultiplyOutputSize(outhost_line_size_[j], exec_batch, total_out_size)) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "output copy size exceeds int64 range");
            return RET_ERR;
        }
        if (!output_layout::SliceByteOffset(outhost_line_size_[j], offset, byte_offset)) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "output copy offset exceeds int64 range");
            return RET_ERR;
        }
        void *dst_ptr = (void *)((BYTE_PTR)outhost_buffer_[j] + byte_offset);
        aclError acl_ret =
            aclrtMemcpy(dst_ptr, total_out_size, outputs[j].GetAddr(), total_out_size, ACL_MEMCPY_DEVICE_TO_HOST);
        if (acl_ret != ACL_SUCCESS) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("aclrtMemcpy output is failed, ret code is ") + std::to_string(acl_ret)).c_str());
            return RET_ERR;
        }
    }
    return RET_OK;
}

// 标记哪些输出必须等执行完才能知道形状
int Inference::InitRuntimeOutputFlags(int batch_total)
{
    const size_t output_count = model_state_->GetOutputCount();
    std::lock_guard<std::mutex> lock(runtime_output_mutex_);
    output_runtime_shape_.assign(output_count, false);
    runtime_layout_.assign(output_count, RuntimeOutputLayout{});
    for (size_t j = 0; j < output_count; j++) {
        output_runtime_shape_[j] = shape_policy::NeedsRuntimeShape(output_tensor_info_[j].tensor_dims_);
        if (output_runtime_shape_[j]) {
            runtime_layout_[j].item_offsets.assign(static_cast<size_t>(batch_total) + 1, 0);
            runtime_layout_[j].item_dims.assign(static_cast<size_t>(batch_total), std::vector<int64_t>{});
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                        (std::string("output ") + std::to_string(j) + " still has unknown dims after calculation")
                            .c_str());
        }
    }
    return RET_OK;
}

bool Inference::NeedsRuntimeOutputShape(size_t output_index) const
{
    return output_index < output_runtime_shape_.size() && output_runtime_shape_[output_index];
}

// 取 GE 返回张量的形状
void Inference::CollectRuntimeOutputDims(gert::Tensor &output, std::vector<int64_t> &dims) const
{
    const gert::Shape &origin_shape = output.GetOriginShape();
    dims.clear();
    dims.reserve(origin_shape.GetDimNum());
    for (size_t k = 0; k < origin_shape.GetDimNum(); k++) {
        dims.push_back(origin_shape.GetDim(k));
    }
}

// 校验 GE 返回的形状：字节数要和 GetSize() 对得上，且一次执行多个 item 时必须真的含 batch 维。
// 像 NonZero 这种输出与 batch 无关的模型，一次执行没办法拆成每 item 一段，这里明确拒绝，
// 避免算出静默错误的内存偏移。
int Inference::ValidateRuntimeOutputShape(size_t output_index, const std::vector<int64_t> &dims, int64_t total_bytes,
                                          int exec_batch)
{
    output_layout::OutputBytes shape_bytes =
        output_layout::StaticOutputBytes(GetValueByKey(model_state_->GetOutputClientTensors()[output_index].dtype_),
                                         dims, false, 1);
    if (shape_bytes.ok && shape_bytes.total_bytes != total_bytes) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("runtime output ") + std::to_string(output_index) + " shape bytes " +
                     std::to_string(shape_bytes.total_bytes) + " mismatch tensor size " + std::to_string(total_bytes))
                        .c_str());
        return RET_ERR;
    }

    // 一次执行跨多个请求、且 GE 返回的形状不含 batch 维时才真的无法按请求拆分：
// 那种情况下整个张量是一个整体（如 NonZero 的输出），按字节均分给各请求会错位。
// 若这批只属于一个请求（请求自身带 batch，如 max_batch_size=0 时输入第 0 维是 2），
// 整个张量本来就归它，均分后按 item 区间整体切片是正确的，不能拒绝。
    if (exec_batch > 1 && current_request_count_ > 1) {
        const size_t config_rank = output_tensor_info_[output_index].tensor_dims_.size();
        const bool ge_has_batch =
            !dims.empty() && dims.size() == config_rank + 1 && dims[0] == static_cast<int64_t>(exec_batch);
        if (!ge_has_batch) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("runtime output ") + std::to_string(output_index) +
                         " has no batch dim but was executed with batch " + std::to_string(exec_batch) +
                         "; such an output cannot be split per item, run this model without batching")
                            .c_str());
            return RET_ERR;
        }
    }
    return RET_OK;
}

// 锁内完成：按 item 记账 → 需要时扩容主机缓冲 → 直接回拷本次执行的数据。
// 扩容会切换缓冲地址，所以"扩容"和"回拷"必须在同一把锁内，否则先算出目标地址的线程
// 会把数据写进已被替换掉的旧块（数据丢失）。用串行回拷换正确性。
int Inference::StageRuntimeOutput(size_t output_index, const std::vector<int64_t> &dims, gert::Tensor &output,
                                  int exec_batch, int item_offset, void *&host_buffer)
{
    const int64_t total_bytes = static_cast<int64_t>(output.GetSize());
    std::lock_guard<std::mutex> lock(runtime_output_mutex_);
    RuntimeOutputLayout &layout = runtime_layout_[output_index];

    std::string error;
    if (!output_layout::AppendItemBytes(layout.item_offsets, item_offset, exec_batch, total_bytes, error)) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("runtime output ") + std::to_string(output_index) + " layout failed: " + error)
                        .c_str());
        return RET_ERR;
    }
    for (int i = 0; i < exec_batch; i++) {
        layout.item_dims[static_cast<size_t>(item_offset + i)] = dims;
    }

    const int64_t byte_offset = layout.item_offsets[static_cast<size_t>(item_offset)];
    const int64_t byte_size = layout.item_offsets[static_cast<size_t>(item_offset + exec_batch)] - byte_offset;
    if (byte_size <= 0) {
        // 空输出是合法结果（例如 NonZero 没有任何非零元素），没有字节需要回拷
        return RET_OK;
    }

    const int64_t needed = byte_offset + byte_size;
    const int64_t new_capacity = output_layout::NextHostCapacity(layout.host_capacity, needed);
    if (new_capacity > 0) {
        void *new_buffer = nullptr;
        aclError acl_ret = aclrtMallocHost(&new_buffer, new_capacity);
        if (acl_ret != ACL_SUCCESS) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("malloc runtime output host buffer failed, ret is:") +
                         std::to_string(static_cast<int>(acl_ret)))
                            .c_str());
            return RET_ERR;
        }
        if (host_buffer != nullptr && layout.host_capacity > 0) {
            std::copy((BYTE_PTR)host_buffer, (BYTE_PTR)host_buffer + layout.host_capacity, (BYTE_PTR)new_buffer);
            // 所有回拷都在本锁内，不可能有线程仍在用旧缓冲，可以立即释放
            aclrtFreeHost(host_buffer);
        }
        host_buffer = new_buffer;
        layout.host_capacity = new_capacity;
    }

    void *dst_ptr = (void *)((BYTE_PTR)host_buffer + byte_offset);
    aclError acl_ret = aclrtMemcpy(dst_ptr, byte_size, output.GetAddr(), byte_size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (acl_ret != ACL_SUCCESS) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("aclrtMemcpy output is failed, ret code is ") + std::to_string(acl_ret)).c_str());
        return RET_ERR;
    }
    return RET_OK;
}

// 用 GE 返回的实际形状/字节数确定本次执行产生的输出布局，并把该 item 区间的数据
// 直接回拷到主机缓冲。同一个合并 batch 里不同 item 的输出大小可以不同（例如 NonZero），
// 因此这里只按 item 记账，不再要求整批等长。
int Inference::ResolveRuntimeOutputShape(size_t output_index, gert::Tensor &output, int exec_batch, int item_offset,
                                         void *&host_buffer)
{
    std::vector<int64_t> dims;
    CollectRuntimeOutputDims(output, dims);
    if (ValidateRuntimeOutputShape(output_index, dims, static_cast<int64_t>(output.GetSize()), exec_batch) != RET_OK) {
        return RET_ERR;
    }
    return StageRuntimeOutput(output_index, dims, output, exec_batch, item_offset, host_buffer);
}

int Inference::ExecuteInferenceCycleV2(Scheduler::Instance *instance, std::vector<void *> &indev_buffer_,
                                       std::vector<int> &indev_line_size_, std::vector<void *> &outhost_buffer_,
                                       std::vector<int64_t> &outhost_line_size_, std::vector<gert::Tensor> &inputs,
                                       std::vector<gert::Tensor> &outputs, int exec_batch, int cycle_count,
                                       int instance_index, const std::vector<int> &instance_offset)
{
    for (int k = 0; k < cycle_count; k++) {
        int offset = instance_offset[instance_index] + k;

        // 带档位的 OM：先绑定 dataset 并设好档位（此时输入 buffer 还是空的），
        // 再从完好的 indev_buffer_ 把数据拷进来，然后再执行。
        // 顺序反过来会让 aclmdlSetDynamicBatchSize 抹掉刚拷进去的数据。
        if (instance->om_model_id != 0 && model_state_->HasOmDynamicGear()) {
            OmGearDataset dataset;
            if (BindOmGearDataset(instance, inputs, outputs, exec_batch, dataset) != RET_OK) {
                ReleaseOmGearDataset(dataset);
                return RET_ERR;
            }
            int copy_ret = CopyOneBatchInputsV2(indev_buffer_, indev_line_size_, inputs, exec_batch, offset);
            if (copy_ret == RET_OK) {
                copy_ret = ExecuteOmDataset(instance, dataset);
            }
            ReleaseOmGearDataset(dataset);
            if (copy_ret != RET_OK) {
                return RET_ERR;
            }
        } else {
            // one batch 循环 cycle_count 次，从 dev 侧复制数据到 dev 侧
            if (cycle_count > 1 && exec_batch == 1 &&
                CopyOneBatchInputsV2(indev_buffer_, indev_line_size_, inputs, exec_batch, offset) != RET_OK) {
                return RET_ERR;
            }
            if (ExecuteGraphAndSyncV2(instance, inputs, outputs) != RET_OK) {
                return RET_ERR;
            }
        }
        if (CopyOutputsToHostV2(outhost_buffer_, outhost_line_size_, outputs, exec_batch, offset) != RET_OK) {
            return RET_ERR;
        }
    }
    return RET_OK;
}

// 准备输出张量
int Inference::PrepareOutputTensors(std::vector<int64_t> &outhost_line_size_, int exec_batch,
                                    std::vector<void *> &outdev_buffer_, std::vector<gert::Tensor> &outputs)
{
    aclError acl_ret;
    outputs.resize(model_state_->GetOutputCount());

    for (size_t j = 0; j < model_state_->GetOutputCount(); j++) {
        if (NeedsRuntimeOutputShape(j)) {
            // 交给 GE 分配输出内存，执行后从 tensor 里读回形状和地址
            outputs[j] = gert::Tensor{};
            continue;
        }
        int64_t total_out_size = 0;
        // 带档位的 OM：ACL 要求 buffer 按最大档准备，实际只回拷 exec_batch 那么多
        int64_t alloc_batch = exec_batch;
        if (model_state_->GetModelType() == ModelState::ModelType::OM && model_state_->HasOmDynamicGear()) {
            const uint64_t max_gear = model_state_->GetOmMaxBatchGear();
            if (max_gear > static_cast<uint64_t>(exec_batch)) {
                alloc_batch = static_cast<int64_t>(max_gear);
            }
        }
        if (!CheckedMultiplyOutputSize(outhost_line_size_[j], static_cast<int>(alloc_batch), total_out_size)) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "output allocation size exceeds int64 range");
            return RET_ERR;
        }
        void *out_dev_buffer = nullptr;
        acl_ret = aclrtMalloc(&out_dev_buffer, total_out_size, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (acl_ret != ACL_ERROR_NONE) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("malloc host buffer failed, ret is:") + std::to_string(static_cast<int>(acl_ret)))
                            .c_str());
            return RET_ERR;
        }
        outdev_buffer_.push_back(out_dev_buffer);

        // 构建输出张量
        if (BuildOutputTensor(j, exec_batch, out_dev_buffer, outputs[j]) != RET_OK) {
            return RET_ERR;
        }
    }
    return RET_OK;
}

// 构建输出张量
int Inference::BuildOutputTensor(size_t output_index, int exec_batch, void *out_dev_buffer, gert::Tensor &tensor)
{
    std::initializer_list<int64_t> origin_shape_list_out;
    std::initializer_list<int64_t> storage_shape_listt_out;
    gert::StorageShape output_shape(origin_shape_list_out, storage_shape_listt_out);

    gert::Shape &origin_shape_out = output_shape.MutableOriginShape();
    gert::Shape &storage_shape_out = output_shape.MutableStorageShape();

    if (model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL || model_state_->GetDynamicBatchSupport()) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("output exec_batch append dim is ") + std::to_string(exec_batch)).c_str());
        origin_shape_out.AppendDim(exec_batch);
        storage_shape_out.AppendDim(exec_batch);
    }

    vector<int64_t> dims_out = output_tensor_info_[output_index].tensor_dims_;
    for (auto dim : dims_out) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("output append dim is ") + std::to_string(dim)).c_str());
        origin_shape_out.AppendDim(dim);
        storage_shape_out.AppendDim(dim);
    }

    ge::DataType output_dtype = TransToGeData(model_state_->GetOutputClientTensors()[output_index].dtype_);
    if (output_dtype == ge::DT_MAX) {
        LOG_MESSAGE(
            TRITONSERVER_LOG_ERROR,
            (std::string("TransToGeData failed, ret is:") + std::to_string(static_cast<int>(output_dtype))).c_str());
        return RET_ERR;
    }

    gert::StorageFormat output_format(ge::FORMAT_ND, ge::FORMAT_ND, {});
    tensor = {output_shape, output_format, gert::kOnDeviceHbm, output_dtype, out_dev_buffer};

    return RET_OK;
}

// 执行单个推理实例
int Inference::ExecuteSingleInferenceV2(Scheduler::Instance *instance, int instance_index, int instance_count,
                                        std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                        std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                                        const std::vector<int> &instance_offset,
                                        const std::vector<int> &batch_result)

{
    int batch = batch_result[instance_index];
    if (batch == 0) {
        return RET_OK;  // 无需执行
    }

    int exec_batch;
    int cycle_count;
    GetExecutionBatchParams(batch, exec_batch, cycle_count);

    aclrtSetCurrentContext(instance->context);

    std::vector<void *> outdev_buffer_;
    std::vector<gert::Tensor> inputs;
    std::vector<gert::Tensor> outputs;
    std::vector<void *> oneBtachDev;

    // 准备输入张量
    if (PrepareInputTensorsV2(indev_line_size_, exec_batch, instance_index, instance_offset[instance_index],
                              indev_buffer_, inputs, cycle_count, oneBtachDev) != RET_OK) {
        FreeDevResources(outdev_buffer_);
        FreeDevResources(oneBtachDev);
        return RET_ERR;
    }

    // 准备输出张量
    if (PrepareOutputTensors(outhost_line_size_, exec_batch, outdev_buffer_, outputs) != RET_OK) {
        FreeDevResources(outdev_buffer_);
        FreeDevResources(oneBtachDev);
        return RET_ERR;
    }

    // 执行推理循环
    if (ExecuteInferenceCycleV2(instance, indev_buffer_, indev_line_size_, outhost_buffer_, outhost_line_size_, inputs,
                                outputs, exec_batch, cycle_count, instance_index, instance_offset) != RET_OK) {
        FreeDevResources(outdev_buffer_);
        FreeDevResources(oneBtachDev);
        return RET_ERR;
    }

    FreeDevResources(outdev_buffer_);
    FreeDevResources(oneBtachDev);
    return RET_OK;
}

// 处理单个推理实例的公共方法
int Inference::ProcessSingleInstanceV2(Scheduler::Instance *instance, int instance_index, int instance_count,
                                       std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                       std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                                       const std::vector<int> &instance_offset, const std::vector<int> &batch_result,

                                       int &success_count, int &invalid_count)
{
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("instance_index: ") + std::to_string(instance_index) +
                                           " :batch: " + std::to_string(batch_result[instance_index]))
                                              .c_str());

    int batch = batch_result[instance_index];
    if (batch == 0) {
        invalid_count++;
        return RET_OK;  // 无效实例，但不算错误
    }

    int result = ExecuteSingleInferenceV2(instance, instance_index, instance_count, indev_buffer_, indev_line_size_,
                                          outhost_buffer_, outhost_line_size_, instance_offset, batch_result);
    if (result == RET_OK) {
        success_count++;
    }

    return result;
}

// 串行执行推理（不使用线程）
int Inference::ExecuteInferenceV2(const std::vector<Scheduler::Instance *> &instances,
                                  std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                  std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                                  const std::vector<int> &instance_offset, const std::vector<int> &batch_result)
{
    if (instances.empty()) {
        return RET_OK;  // 没有实例，直接返回成功
    }

    int success_count = 0;
    int invalid_count = 0;

    for (size_t instance_index = 0; instance_index < instances.size(); instance_index++) {
        int ret = ProcessSingleInstanceV2(instances[instance_index], instance_index, instances.size(), indev_buffer_,
                                          indev_line_size_, outhost_buffer_, outhost_line_size_, instance_offset,
                                          batch_result, success_count, invalid_count);
        if (ret == RET_ERR) {
            return RET_ERR;
        }
    }

    return CheckInferenceResult(success_count, invalid_count, instances.size());
}

int Inference::ExecuteInferenceParallelV2(const std::vector<Scheduler::Instance *> &instances,
                                          std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                          std::vector<void *> &outhost_buffer_,
                                          std::vector<int64_t> &outhost_line_size_,
                                          const std::vector<int> &instance_offset,
                                          const std::vector<int> &batch_result)
{
    if (instances.empty()) {
        return RET_OK;  // 没有实例，直接返回成功
    }

    std::vector<std::thread> threads;
    std::mutex mu;
    std::atomic<int> success_count{0};
    std::atomic<int> invalid_count{0};

    for (size_t instance_index = 0; instance_index < instances.size(); instance_index++) {
        threads.emplace_back([this, &mu, &success_count, &invalid_count, instance = instances[instance_index],
                              instance_index, count = instances.size(), &indev_buffer_, &indev_line_size_,
                              &outhost_buffer_, &outhost_line_size_, &instance_offset, &batch_result]() {
            // 使用局部变量来收集结果，然后原子更新
            int local_success = 0;
            int local_invalid = 0;

            ProcessSingleInstanceV2(instance, instance_index, count, indev_buffer_, indev_line_size_, outhost_buffer_,
                                    outhost_line_size_, instance_offset, batch_result, local_success, local_invalid);

            // 原子更新计数
            if (local_invalid > 0) {
                invalid_count += local_invalid;
            }
            if (local_success > 0) {
                success_count += local_success;
            }
        });
    }

    JoinAllThreads(threads);
    return CheckInferenceResult(success_count, invalid_count, instances.size());
}

// 检查推理结果的公共方法
int Inference::CheckInferenceResult(int success_count, int invalid_count, int total_instances)
{
    if (success_count != (total_instances - invalid_count) || invalid_count == total_instances) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "infer output failed!");
        return RET_ERR;
    }
    return RET_OK;
}

// 执行前绑定 aclrtContext。instances 为空表示调度器没拿到任何可用实例
// （instance_exec_blocks/device_exec_blocks 被配成 0 时会出现），
// 此时直接解引用 instances[0] 会让进程在请求阶段崩溃。
int Inference::SetInferenceContext(const std::vector<Scheduler::Instance *> &instances)
{
    if (instances.empty()) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    "no available scheduler instance, check instance_exec_blocks/device_exec_blocks config");
        return RET_ERR;
    }
    aclrtContext nowContext;
    aclrtGetCurrentContext(&nowContext);
    if (nowContext != instances[0]->context) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "process request setcurrentContext ");
        aclrtSetCurrentContext(instances[0]->context);
    }
    return RET_OK;
}

int Inference::PrepareInferenceData(int batch_total, const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                                    const std::vector<int> &batch_result, std::vector<int> &input_offset,
                                    std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                    std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outsize,
                                    std::vector<int64_t> &outhost_line_size_)
{
    // 记录本批合并了多少个请求：运行期形状的输出能否按字节拆给各请求取决于这一点
    current_request_count_ = static_cast<int>(batch_tasks.size());
    // 提取输入信息
    if (ExtractCombineInputInfoV2(batch_total, batch_tasks, batch_result, input_offset, indev_buffer_,
                                  indev_line_size_) != RET_OK) {
        return RET_ERR;
    }

    // 计算未知维度
    if (CalcNegativeOne() != RET_OK) {
        return RET_ERR;
    }

    // 准备输出缓冲区
    if (PrepareOutputBuffersV2(outhost_buffer_, outsize, outhost_line_size_, batch_total) != RET_OK) {
        FreeHostResourcesV2(outhost_buffer_);
        return RET_ERR;
    }

    return RET_OK;
}

int Inference::DispatchInference(const std::vector<Scheduler::Instance *> &instances,
                                 std::vector<void *> &indev_buffer_,
                                 std::vector<int> &indev_line_size_, std::vector<void *> &outhost_buffer_,
                                 std::vector<int64_t> &outhost_line_size_, const std::vector<int> &instance_offset,
                                 const std::vector<int> &instance_batch)
{
    if (instances.size() == 1) {
        if (ExecuteInferenceV2(instances, indev_buffer_, indev_line_size_, outhost_buffer_, outhost_line_size_,
                               instance_offset, instance_batch) == RET_ERR) {
            return RET_ERR;
        }
    } else {
        if (ExecuteInferenceParallelV2(instances, indev_buffer_, indev_line_size_, outhost_buffer_, outhost_line_size_,
                                       instance_offset, instance_batch) == RET_ERR) {
            return RET_ERR;
        }
    }
    return RET_OK;
}

// 计算某个请求在某个输出上的字节区间：运行期形状按 item 记账取，静态形状按行字节乘 batch 数。
int Inference::BuildRequestOutputRange(size_t output_index, int item_offset, int item_count,
                                       const std::vector<int64_t> &outhost_line_size_, int64_t &byte_offset,
                                       int64_t &byte_size)
{
    if (NeedsRuntimeOutputShape(output_index)) {
        const RuntimeOutputLayout &layout = runtime_layout_[output_index];
        const bool include_batch = model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL ||
                                   model_state_->GetDynamicBatchSupport();
        // GE 返回的形状是否带 batch 维，按 rank 与配置对比判断（带则首维是 batch，不参与比较）
        const size_t config_rank = output_tensor_info_[output_index].tensor_dims_.size();
        const bool skip_first_dim = include_batch && static_cast<size_t>(item_offset) < layout.item_dims.size() &&
                                    layout.item_dims[static_cast<size_t>(item_offset)].size() == config_rank + 1;
        std::string error;
        if (!output_layout::SameItemDims(layout.item_dims, item_offset, item_count, skip_first_dim, error)) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("runtime output ") + std::to_string(output_index) + ": " + error).c_str());
            return RET_ERR;
        }
        if (!output_layout::SliceItemRange(layout.item_offsets, item_offset, item_count, byte_offset, byte_size,
                                           error)) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                        (std::string("runtime output ") + std::to_string(output_index) + ": " + error).c_str());
            return RET_ERR;
        }
        return RET_OK;
    }

    if (!CheckedMultiplyOutputSize(outhost_line_size_[output_index], item_count, byte_size)) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "response output size exceeds int64 range");
        return RET_ERR;
    }
    if (!output_layout::SliceByteOffset(outhost_line_size_[output_index], item_offset, byte_offset)) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, "response output offset exceeds int64 range");
        return RET_ERR;
    }
    return RET_OK;
}

int Inference::BuildCombineResponses(const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                                     const std::vector<void *> &outhost_buffer_, const std::vector<int> &batch_result,
                                     const std::vector<int> &input_offset,
                                     const std::vector<int64_t> &outhost_line_size_,
                                     RequestTimestamps &timestamps)
{
    for (size_t i = 0; i < batch_tasks.size(); i++) {
        std::vector<int64_t> single_outsize_;
        std::vector<int64_t> single_offset_;
        for (size_t j = 0; j < model_state_->GetOutputCount(); j++) {
            int64_t byte_offset = 0;
            int64_t byte_size = 0;
            if (BuildRequestOutputRange(j, input_offset[i], batch_result[i], outhost_line_size_, byte_offset,
                                        byte_size) != RET_OK) {
                return RET_ERR;
            }
            single_offset_.push_back(byte_offset);
            single_outsize_.push_back(byte_size);
        }
        if (BuildComblineResponse(batch_tasks[i], outhost_buffer_, single_offset_, single_outsize_, batch_result[i],
                                  input_offset[i], timestamps) != RET_OK) {
            return RET_ERR;
        }
    }

    // 整批统计：便于 Triton 计算 batch 维度的吞吐指标
    if (model_instance_ != nullptr) {
        LOG_IF_ERROR(TRITONBACKEND_ModelInstanceReportBatchStatistics(
            model_instance_, static_cast<size_t>(GetTotalBatch(batch_result)), timestamps.exec_start_ns,
            timestamps.compute_start_ns, timestamps.compute_end_ns, timestamps.exec_end_ns),
            "failed reporting batch statistics");
    }
    return RET_OK;
}

// 清空各实例上一轮采集到的计算结束时刻，避免复用旧值
void Inference::ResetInstanceComputeEnd(const std::vector<Scheduler::Instance *> &instances)
{
    for (auto *instance : instances) {
        instance->compute_end_ns = 0;
    }
}

// 取所有实例中最晚的 GE 执行结束时刻作为 compute_end（多实例/多 cycle 聚合）。
// 与 onnxruntime 后端一致：compute_end 停在 GE 执行完成处，输出回拷计入 compute_output。
void Inference::AggregateComputeEnd(const std::vector<Scheduler::Instance *> &instances, RequestTimestamps &timestamps)
{
    for (const auto *instance : instances) {
        if (instance->compute_end_ns > timestamps.compute_end_ns) {
            timestamps.compute_end_ns = instance->compute_end_ns;
        }
    }
    if (timestamps.compute_end_ns == 0) {
        // 兜底：没有采集到实例时间戳时退回当前时刻
        SET_TIMESTAMP(timestamps.compute_end_ns);
    }
}

int Inference::ProcessCombineRequestV2(const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                                       const std::vector<Scheduler::Instance *> &instances,
                                       const std::vector<int> &batch_result)
{
    // 设置上下文
    if (SetInferenceContext(instances) != RET_OK) {
        return RET_ERR;
    }

    // 准备变量
    std::vector<int64_t> outsize;
    std::vector<void *> outhost_buffer_;
    std::vector<void *> indev_buffer_;
    std::vector<int> indev_line_size_;
    std::vector<int64_t> outhost_line_size_;
    std::vector<int> input_offset;
    int batch_total = GetTotalBatch(batch_result);
    // 统计时间点：本次 execute 的起点
    RequestTimestamps timestamps;
    SET_TIMESTAMP(timestamps.exec_start_ns);
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("batch_total: ") + std::to_string(batch_total)).c_str());

    // 准备推理数据（输入提取、维度计算、输出缓冲区准备）
    if (PrepareInferenceData(batch_total, batch_tasks, batch_result, input_offset,
                            indev_buffer_, indev_line_size_, outhost_buffer_, outsize,
                            outhost_line_size_) != RET_OK) {
        FreeDevResources(indev_buffer_);
        FreeHostResourcesV2(outhost_buffer_);
        return RET_ERR;
    }

    // 计算批次分布
    std::vector<int> instance_offset;
    std::vector<int> instance_batch;
    int instance_count = instances.size();
    CalculateBatchDistribution(batch_total, instance_count, instance_offset, instance_batch);

    // 执行推理
    ResetInstanceComputeEnd(instances);
    SET_TIMESTAMP(timestamps.compute_start_ns);
    int dispatch_result = DispatchInference(instances, indev_buffer_, indev_line_size_, outhost_buffer_,
                                           outhost_line_size_, instance_offset, instance_batch);
    AggregateComputeEnd(instances, timestamps);
    FreeDevResources(indev_buffer_);
    if (dispatch_result != RET_OK) {
        FreeHostResourcesV2(outhost_buffer_);
        return RET_ERR;
    }

    // 构建响应；exec_end 在 BuildComblineResponse 里写完全部响应输出后再刷新，
    // 这里先给一个兜底值，避免没有请求被处理时该字段为 0
    SET_TIMESTAMP(timestamps.exec_end_ns);
    if (BuildCombineResponses(batch_tasks, outhost_buffer_, batch_result, input_offset,
                              outhost_line_size_, timestamps) != RET_OK) {
        FreeHostResourcesV2(outhost_buffer_);
        return RET_ERR;
    }

    FreeHostResourcesV2(outhost_buffer_);
    return RET_OK;
}

// 构建响应
int Inference::BuildComblineResponse(TRITONBACKEND_Request *request, const std::vector<void *> &outhost_buffer_,
                                     const std::vector<int64_t> &output_offsets, const std::vector<int64_t> &outsize,
                                     int batch_total, int item_offset, RequestTimestamps &timestamps)

{
    TRITONBACKEND_Response *response;
    TRITONBACKEND_ResponseNew(&response, request);

    for (size_t j = 0; j < model_state_->GetOutputCount(); j++) {
        void *outhost_buffer = (BYTE_PTR)(outhost_buffer_[j] + output_offsets[j]);
        if (BuildSingleCombineOutput(response, j, outhost_buffer, outsize[j], batch_total, item_offset) != RET_OK) {
            TRITONBACKEND_ResponseDelete(response);
            return RET_ERR;
        }
    }

    // 输出已写入 Triton 响应缓冲区，此时才算本次执行结束（与 onnxruntime 后端一致）
    SET_TIMESTAMP(timestamps.exec_end_ns);

    TRITONSERVER_Error *error = TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, nullptr);
    if (error != nullptr) {
        TRITONBACKEND_ResponseDelete(response);
        TRITONSERVER_ErrorDelete(error);
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("TRITONBACKEND_ResponseSend failed, ")).c_str());
        return RET_ERR;
    }
    // 响应发送成功后、释放请求之前上报本请求的耗时统计
    if (model_instance_ != nullptr) {
        LOG_IF_ERROR(TRITONBACKEND_ModelInstanceReportStatistics(
            model_instance_, request, true, timestamps.exec_start_ns, timestamps.compute_start_ns,
            timestamps.compute_end_ns, timestamps.exec_end_ns),
            "failed reporting request statistics");
    }
    LOG_IF_ERROR(TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL), "failed releasing request");

    return RET_OK;
}

// 构建单个输出
int Inference::BuildSingleCombineOutput(TRITONBACKEND_Response *response, size_t output_index, void *outhost_buffer,
                                        int64_t buffer_size, int batch_total, int item_index)
{
    string output_name = model_state_->GetOutputClientTensors()[output_index].name_;
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("current  output_name ") + output_name).c_str());

    TRITONBACKEND_Output *output = nullptr;
    uint32_t size = static_cast<uint32_t>(model_state_->GetOutputClientTensors()[output_index].dims_.size());

    if (model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL || model_state_->GetDynamicBatchSupport()) {
        size += 1;
    }

    std::unique_ptr<int64_t[]> shape_out = CreateOutputShape(output_index, size, batch_total, item_index);
    if (!shape_out) {
        return RET_ERR;
    }

    TRITONSERVER_Error *error = TRITONBACKEND_ResponseOutput(
        response, &output, model_state_->GetOutputClientTensors()[output_index].name_.c_str(),
        static_cast<TRITONSERVER_DataType>(model_state_->GetOutputClientTensors()[output_index].dtype_),
        shape_out.get(), size);

    if (error != nullptr) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR, (std::string("TRITONBACKEND_ResponseOutput failed, ")).c_str());
        return RET_ERR;
    }

    void *buffer_out;
    TRITONSERVER_MemoryType memory_type_out = TRITONSERVER_MEMORY_CPU;
    int64_t memory_type_id_out = 0;
    error = TRITONBACKEND_OutputBuffer(output, &buffer_out, buffer_size, &memory_type_out, &memory_type_id_out);
    if (error != nullptr) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("TRITONBACKEND_OutputBuffer failed, ")).c_str());
        return RET_ERR;
    }

    std::copy((BYTE_PTR)outhost_buffer, (BYTE_PTR)outhost_buffer + buffer_size, (BYTE_PTR)buffer_out);
    return RET_OK;
}

// 创建输出形状数组
std::unique_ptr<int64_t[]> Inference::CreateOutputShape(size_t output_index, uint32_t &size, int batch_total,
                                                        int item_index)
{
    // 运行期取到的形状来自 GE，是否含 batch 维取决于图本身的输出 rank：
    //   GE rank == 配置 rank      → 不含 batch 维（如 NonZero 输出 [2,N]），需要补上
    //   GE rank == 配置 rank + 1  → 已含 batch 维（如 CRNN 输出 [N,T,C]），只改第一维
    if (NeedsRuntimeOutputShape(output_index) && output_index < runtime_layout_.size()) {
        const std::vector<std::vector<int64_t>> &item_dims = runtime_layout_[output_index].item_dims;
        if (item_index >= 0 && static_cast<size_t>(item_index) < item_dims.size() &&
            !item_dims[static_cast<size_t>(item_index)].empty()) {
            const bool include_batch = model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL ||
                                       model_state_->GetDynamicBatchSupport();
            const std::vector<int64_t> &ge_dims = item_dims[static_cast<size_t>(item_index)];
            const size_t config_rank = output_tensor_info_[output_index].tensor_dims_.size();
            const bool ge_has_batch = include_batch && ge_dims.size() == config_rank + 1;

            std::vector<int64_t> runtime_dims;
            if (include_batch && !ge_has_batch) {
                runtime_dims.reserve(ge_dims.size() + 1);
                runtime_dims.push_back(batch_total);
                runtime_dims.insert(runtime_dims.end(), ge_dims.begin(), ge_dims.end());
            } else {
                runtime_dims = ge_dims;
                if (include_batch && !runtime_dims.empty()) {
                    runtime_dims[0] = batch_total;
                }
            }

            size = static_cast<uint32_t>(runtime_dims.size());
            std::unique_ptr<int64_t[]> shape_out = std::make_unique<int64_t[]>(size);
            for (size_t k = 0; k < runtime_dims.size(); k++) {
                shape_out[k] = runtime_dims[k];
            }
            return shape_out;
        }
    }

    std::unique_ptr<int64_t[]> shape_out = std::make_unique<int64_t[]>(size);
    if (model_state_->GetInferMode() == ModelState::InferMode::DYNAMICMODEL || model_state_->GetDynamicBatchSupport()) {
        shape_out[0] = batch_total;
        for (size_t k = 0; k < output_tensor_info_[output_index].tensor_dims_.size(); k++) {
            shape_out[k + 1] = output_tensor_info_[output_index].tensor_dims_[k];
        }
    } else {
        for (size_t k = 0; k < size; k++) {
            shape_out[k] = output_tensor_info_[output_index].tensor_dims_[k];
        }
    }

    return shape_out;
}

bool Inference::IsOperator(char c)
{
    return c == '+' || c == '-' || c == '*' || c == '/';
}

// 辅助函数：获取运算符优先级
int Inference::GetPriority(char op)
{
    if (op == '+' || op == '-')
        return PRIORITY_MID;
    if (op == '*' || op == '/')
        return PRIORITY_HIGH;
    return PRIORITY_LOW;
}

// 辅助函数：执行运算
int Inference::Calculate(int a, int b, char op)
{
    switch (op) {
        case '+':
            return a + b;
        case '-':
            return a - b;
        case '*':
            return a * b;
        case '/':
            if (b == 0)
                throw runtime_error("Division by zero");
            return a / b;
        default:
            throw runtime_error("Invalid operator");
    }
}

// 主函数：计算表达式
// 表达式求值内部会 throw runtime_error（除零、非法运算符、空表达式等），
// 异常一旦穿过 TRITONBACKEND_* 的 C ABI 边界就会让 tritonserver 进程直接退出，
// 因此这里统一 catch 并返回错误码，由调用方转成请求级别的错误响应。
int Inference::GetDimNum(const std::map<std::string, int> &values, const std::string &formula, int &dim_num)
{
    try {
        // 步骤1：替换变量名为对应的数值
        string processedFormula = ReplaceVariables(formula, values);

        // 步骤2：将中缀表达式转换为后缀表达式
        vector<string> postfix = InfixToPostfix(processedFormula);

        // 步骤3：计算后缀表达式
        dim_num = EvaluatePostfix(postfix);
    } catch (const std::exception &e) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("failed to evaluate dimension expression \"") + formula + "\": " + e.what()).c_str());
        return RET_ERR;
    } catch (...) {
        LOG_MESSAGE(TRITONSERVER_LOG_ERROR,
                    (std::string("failed to evaluate dimension expression \"") + formula + "\": unknown exception")
                        .c_str());
        return RET_ERR;
    }
    return RET_OK;
}

std::string Inference::ReplaceVariables(const std::string &formula, const std::map<std::string, int> &values)
{
    string result = formula;
    auto isIdentifierChar = [](unsigned char c) { return std::isalnum(c) || c == '_'; };
    for (auto &pair : values) {
        string variable = pair.first;
        string value = to_string(pair.second);

        size_t pos = 0;
        while ((pos = result.find(variable, pos)) != string::npos) {
            bool validBefore = (pos == 0 || !isIdentifierChar(static_cast<unsigned char>(result[pos - 1])));
            bool validAfter = (pos + variable.length() == result.length() ||
                               !isIdentifierChar(static_cast<unsigned char>(result[pos + variable.length()])));

            if (validBefore && validAfter) {
                result.replace(pos, variable.length(), value);
                pos += value.length();
            } else {
                pos += variable.length();
            }
        }
    }
    return result;
}

std::vector<std::string> Inference::InfixToPostfix(const std::string &formula)
{
    stack<char> opStack;
    vector<string> output;
    string currentNumber;

    ProcessFormulaCharacters(formula, opStack, output, currentNumber);
    HandleRemainingOperators(opStack, output);

    return output;
}

void Inference::ProcessFormulaCharacters(const std::string &formula, std::stack<char> &opStack,
                                         std::vector<std::string> &output, std::string &currentNumber)
{
    for (size_t i = 0; i < formula.length(); i++) {
        char c = formula[i];

        if (std::isdigit(static_cast<unsigned char>(c))) {
            // 处理数字（可能有多位）
            currentNumber += c;
        } else {
            ProcessCurrentNumber(currentNumber, output);
            ProcessCharacter(c, opStack, output);
        }
    }

    // 处理最后一个数字
    if (!currentNumber.empty()) {
        output.push_back(currentNumber);
    }
}

void Inference::ProcessCurrentNumber(std::string &currentNumber, std::vector<std::string> &output)
{
    if (!currentNumber.empty()) {
        output.push_back(currentNumber);
        currentNumber.clear();
    }
}

void Inference::ProcessCharacter(char c, std::stack<char> &opStack, std::vector<std::string> &output)
{
    if (c == '(') {
        opStack.push(c);
    } else if (c == ')') {
        ProcessRightParenthesis(opStack, output);
    } else if (IsOperator(c)) {
        ProcessOperator(c, opStack, output);
    }
    // 忽略空格等其他字符
}

void Inference::ProcessRightParenthesis(std::stack<char> &opStack, std::vector<std::string> &output)
{
    // 弹出直到遇到左括号
    while (!opStack.empty() && opStack.top() != '(') {
        output.push_back(string(1, opStack.top()));
        opStack.pop();
    }
    if (!opStack.empty() && opStack.top() == '(') {
        opStack.pop();  // 弹出左括号
    }
}

void Inference::ProcessOperator(char c, std::stack<char> &opStack, std::vector<std::string> &output)
{
    // 处理运算符优先级
    while (!opStack.empty() && GetPriority(opStack.top()) >= GetPriority(c)) {
        output.push_back(string(1, opStack.top()));
        opStack.pop();
    }
    opStack.push(c);
}

void Inference::HandleRemainingOperators(std::stack<char> &opStack, std::vector<std::string> &output)
{
    // 弹出栈中剩余的所有运算符
    while (!opStack.empty()) {
        output.push_back(string(1, opStack.top()));
        opStack.pop();
    }
}

int Inference::EvaluatePostfix(const std::vector<std::string> &postfix)
{
    stack<int> calcStack;

    for (const string &token : postfix) {
        if (token.empty()) {
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(token[0])) ||
            (token.length() > 1 && std::isdigit(static_cast<unsigned char>(token[1])))) {
            // 如果是数字，压入栈中
            calcStack.push(stoi(token));
        } else if (IsOperator(token[0])) {
            // 如果是运算符，弹出两个操作数进行计算
            if (calcStack.size() < OPERATOR_PAIR) {
                throw runtime_error("Invalid expression");
            }
            int b = calcStack.top();
            calcStack.pop();
            int a = calcStack.top();
            calcStack.pop();
            int result = Calculate(a, b, token[0]);
            calcStack.push(result);
        }
    }

    if (calcStack.size() != 1) {
        throw runtime_error("Invalid expression");
    }

    return calcStack.top();
}

void Inference::PrintOutputInfo(
    const std::map<std::pair<size_t, size_t>, triton::backend::npu_ge::ModelState::Express> &m1)
{
    for (auto &p1 : m1) {
        const pair<size_t, size_t> &index = p1.first;
        const ModelState::Express &ex = p1.second;
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "----------------------------------------");
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Output Tensor") + std::to_string(index.first) +
                                               std::string(" dim") + std::to_string(index.second) + " need calc")
                                                  .c_str());
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("ex.expressName ") + ex.expressName).c_str());
        for (auto &m : ex.dimMap) {
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Tensor name: ") + m.first).c_str());
            LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("input tensor") + std::to_string(m.second.first) +
                                                   std::string(" dim") + std::to_string(m.second.second))
                                                      .c_str());
        }
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "----------------------------------------");
    }
}

int Inference::CalcNegativeOne()
{
    // 打印输出张量初始维度
    PrintOutputDimensions();

    std::map<std::pair<size_t, size_t>, triton::backend::npu_ge::ModelState::Express> m1 =
        model_state_->GetInToOutMap();
    if (m1.size() == 0) {
        return RET_OK;
    }

    PrintOutputInfo(m1);

    if (ProcessMapEntries(m1) != RET_OK) {
        return RET_ERR;
    }

    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "Calculation of -1 completed");

    // 打印输出张量最终维度
    PrintOutputDimensions();
    return RET_OK;
}

void Inference::PrintOutputDimensions()
{
    for (size_t i = 0; i < model_state_->GetOutputCount(); i++) {
        if (output_tensor_info_[i].tensor_dims_.size() == 0) {
            output_tensor_info_[i].tensor_dims_ = model_state_->GetOutputClientTensors()[i].dims_;
        }
        std::string output_dims_str = "Output tensor " + std::to_string(i) + " dimensions: [";
        for (size_t j = 0; j < output_tensor_info_[i].tensor_dims_.size(); j++) {
            output_dims_str += std::to_string(output_tensor_info_[i].tensor_dims_[j]) + " ";
        }
        output_dims_str += "]";
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, output_dims_str.c_str());
    }
}

int Inference::ProcessMapEntries(
    const std::map<std::pair<size_t, size_t>, triton::backend::npu_ge::ModelState::Express> &m1)
{
    for (auto &p1 : m1) {
        pair<size_t, size_t> index = p1.first;
        const ModelState::Express &ex = p1.second;
        map<string, int> values1;

        if (model_state_->GetModelNode() ==
            ModelState::ModelMode::NO_MAX_BATCH_FIRST_SAME_NEGATIVE_ONE_HAVE_UNKNOW_DIM ||
            model_state_->GetModelNode() == ModelState::ModelMode::MAX_BATCH_HAVE_UNKNOW_DIM) {
            ProcessValuesWithBatchOffset(ex, values1);
        } else {
            ProcessValuesWithoutBatchOffset(ex, values1);
        }

        // 计算并设置结果
        int dim_num = 0;
        if (GetDimNum(values1, ex.expressName, dim_num) != RET_OK) {
            return RET_ERR;
        }
        output_tensor_info_[index.first].tensor_dims_[index.second] = dim_num;
        LogResult(index);
    }
    return RET_OK;
}

void Inference::ProcessValuesWithBatchOffset(const ModelState::Express &ex, std::map<std::string, int> &values1)
{
    for (auto &pair : ex.dimMap) {
        values1[pair.first] = input_tensor_info_[pair.second.first].tensor_dims_[pair.second.second + 1];
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("tensor name ") + pair.first + std::string(" value: ") +
                     std::to_string(input_tensor_info_[pair.second.first].tensor_dims_[pair.second.second + 1]))
                        .c_str());
    }
}

void Inference::ProcessValuesWithoutBatchOffset(const ModelState::Express &ex, std::map<std::string, int> &values1)
{
    for (auto &pair : ex.dimMap) {
        values1[pair.first] = input_tensor_info_[pair.second.first].tensor_dims_[pair.second.second];
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE,
                    (std::string("tensor name ") + pair.first + std::string(" value: ") +
                     std::to_string(input_tensor_info_[pair.second.first].tensor_dims_[pair.second.second]))
                        .c_str());
    }
}

void Inference::LogResult(const std::pair<size_t, size_t> &index)
{
    LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, (std::string("Result output tensor") + std::to_string(index.first) +
                                           std::string(" dim") + std::to_string(index.second) + std::string(" : ") +
                                           std::to_string(output_tensor_info_[index.first].tensor_dims_[index.second]))
                                              .c_str());
}

int Inference::BatchSplicTasks(std::vector<TRITONBACKEND_Request *> &batch_tasks, std::vector<int> &batch_result)
{
    Scheduler *scheduler = model_state_->GetScheduler();
    std::vector<Scheduler::Instance *> instances =
        scheduler->GetIdleInstances(nullptr, model_state_->GetInstanceExecBlock());
    ScopedInstanceStatusReset reset_instances(*scheduler, instances);
    if (ProcessCombineRequestV2(batch_tasks, instances, batch_result) != RET_OK) {
        return RET_ERR;
    }
    return RET_OK;
}

void Inference::SetBatchTaskAndResult(std::vector<TRITONBACKEND_Request *> &batch_tasks, std::vector<int> &batch_result,
                                      TRITONBACKEND_Request **requests, int i)
{
    ModelState::ModelMode modelmode = model_state_->GetModelNode();
    if (modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME ||
        modelmode == ModelState::ModelMode::NO_MAX_BATCH_FIRST_NOT_SAME_EXIST_NEGATIVE) {
        batch_tasks.push_back(requests[i]);
        batch_result.push_back(1);
        return;
    }
    batch_tasks.push_back(requests[i]);
    TRITONBACKEND_Input *input;
    TRITONBACKEND_RequestInputByIndex(requests[i], 0, &input);

    TRITONSERVER_DataType datatype;
    const int64_t *shape;
    uint32_t dims_count;
    const char *input_name;
    TRITONBACKEND_InputProperties(input, &input_name, &datatype, &shape, &dims_count, nullptr, nullptr);
    batch_result.push_back(shape[0]);
}

int Inference::HandleRequest(TRITONBACKEND_Request **requests, const uint32_t request_count)
{
    if (model_state_->GetDynamicmode().preferred_batch_sizes.size() > 0 &&
        model_state_->GetModelNode() == ModelState::ModelMode::MAX_BATCH && model_state_->GetInToOutMap().size() == 0) {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "Batch Request Start");
        std::vector<TRITONBACKEND_Request *> batch_tasks;
        std::vector<int> batch_result;
        for (size_t i = 0; i < request_count; i++) {
            SetBatchTaskAndResult(batch_tasks, batch_result, requests, i);
        }
        if (BatchSplicTasks(batch_tasks, batch_result) != RET_OK) {
            return RET_ERR;
        }
    } else {
        LOG_MESSAGE(TRITONSERVER_LOG_VERBOSE, "single Request Start");

        for (size_t i = 0; i < request_count; i++) {
            std::vector<TRITONBACKEND_Request *> batch_tasks;
            std::vector<int> batch_result;
            SetBatchTaskAndResult(batch_tasks, batch_result, requests, i);
            if (BatchSplicTasks(batch_tasks, batch_result) != RET_OK) {
                return RET_ERR;
            }
        }
    }
    return RET_OK;
}

}
}
}
