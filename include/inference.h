#ifndef INFERENCE_H
#define INFERENCE_H

#include <vector>
#include <unordered_map>
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <memory>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <thread>
#include <map>
#include <stack>

#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "acl/acl.h"
#include "triton/backend/backend_common.h"
#include "triton/backend/backend_model_instance.h"
#include "triton/backend/backend_model.h"
#include "triton/core/tritonbackend.h"
#include "scheduler.h"
#include "model_state.h"

namespace triton::backend::npu_ge {

// 一次推理执行的四个统计时间点（与 TRITONBACKEND_ModelInstanceReportStatistics 对齐）
struct RequestTimestamps {
    uint64_t exec_start_ns = 0;
    uint64_t compute_start_ns = 0;
    uint64_t compute_end_ns = 0;
    uint64_t exec_end_ns = 0;
};

class Inference {
public:
    Inference(ModelState *model_state, TRITONBACKEND_ModelInstance *model_instance);

    // 线程控制
    std::atomic<Scheduler::Status> status_{Scheduler::Status::IDLE};
    // 超时时间配置参数
    std::chrono::microseconds timeout_;

    // 工具方法
    int GetValueByKey(size_t key) const;
    ge::DataType TransToGeData(size_t key) const;

    void FreeDevResources(std::vector<void *> &dev_buffer_);
    void CalculateBatchDistribution(int batch_total, size_t instance_count, std::vector<int> &instance_offset,
                                    std::vector<int> &batch_result);
    void GetExecutionBatchParams(int batch, int &exec_batch, int &cycle_count);

    int CheckInferenceResult(int success_count, int invalid_count, int total_instances);
    std::unique_ptr<int64_t[]> CreateOutputShape(size_t output_index, uint32_t &size, int batch_total);

    int Start();
    void InitTypeMappings();

    int BatchSplicTasks(std::vector<TRITONBACKEND_Request *> &batch_tasks, std::vector<int> &batch_result);

    void CalculateCombineBatchDistribution(std::vector<int> &input_offset, const std::vector<int> &batch_combine);
    int BuildComblineResponse(TRITONBACKEND_Request *request, const std::vector<void *> &outhost_buffer_,
                              const std::vector<int64_t> &outsize, int batch_total, int input_offset,
                              const std::vector<int64_t> &outhost_line_size_, RequestTimestamps &timestamps);
    int GetTotalBatch(const std::vector<int> &batch_result);

    int BuildSingleCombineOutput(TRITONBACKEND_Response *response, size_t output_index, void *outhost_buffer,
                                 int64_t buffer_size, int batch_total);
    void JoinAllThreads(std::vector<std::thread> &threads);
    ModelState *model_state_ = nullptr;

    struct ModelTensorInfo {
        std::string name_;
        size_t dtype_;
        std::vector<int64_t> tensor_dims_;
    };
    std::vector<ModelTensorInfo> input_tensor_info_;
    std::vector<ModelTensorInfo> output_tensor_info_;
    void SetTensorInfo(ModelState *model_state_);
    bool IsOperator(char c);
    int GetPriority(char op);
    int Calculate(int a, int b, char op);
    int GetDimNum(const std::map<std::string, int> &values, const std::string &formula, int &dim_num);
    void PrintOutputInfo(const std::map<std::pair<size_t, size_t>, triton::backend::npu_ge::ModelState::Express> &m1);
    void PrintModelTensorInfo(const std::vector<ModelTensorInfo> &tensor_info);
    int CalcNegativeOne();
    int HandleRequest(TRITONBACKEND_Request **requests, const uint32_t request_count);
    void SetBatchTaskAndResult(std::vector<TRITONBACKEND_Request *> &batch_tasks, std::vector<int> &batch_result,
                               TRITONBACKEND_Request **requests, int i);
    std::string ReplaceVariables(const std::string &formula, const std::map<std::string, int> &values);
    std::vector<std::string> InfixToPostfix(const std::string &formula);
    int EvaluatePostfix(const std::vector<std::string> &postfix);
    void PrintOutputDimensions();
    int ProcessMapEntries(const std::map<std::pair<size_t, size_t>, triton::backend::npu_ge::ModelState::Express> &m1);
    void ProcessValuesWithBatchOffset(const ModelState::Express &ex, std::map<std::string, int> &values1);
    void ProcessValuesWithoutBatchOffset(const ModelState::Express &ex, std::map<std::string, int> &values1);
    void LogResult(const std::pair<size_t, size_t> &index);
    bool CanCombine(ModelState *model_state);
    void ProcessFormulaCharacters(const std::string &formula, std::stack<char> &opStack,
                                  std::vector<std::string> &output, std::string &currentNumber);
    int BuildOutputTensor(size_t output_index, int exec_batch, void *out_dev_buffer, gert::Tensor &tensor);
    void ProcessCurrentNumber(std::string &currentNumber, std::vector<std::string> &output);
    void ProcessCharacter(char c, std::stack<char> &opStack, std::vector<std::string> &output);
    void ProcessRightParenthesis(std::stack<char> &opStack, std::vector<std::string> &output);
    void ProcessOperator(char c, std::stack<char> &opStack, std::vector<std::string> &output);
    void HandleRemainingOperators(std::stack<char> &opStack, std::vector<std::string> &output);
    int PrepareOutputTensors(std::vector<int64_t> &outhost_line_size_, int exec_batch,
                             std::vector<void *> &outdev_buffer_, std::vector<gert::Tensor> &outputs);
    int AllocateSingleMemoryV2(ModelState *model_state, size_t j, std::vector<void *> &indev_buffer_,
                               std::vector<int> &indev_line_size_, const int64_t *shape, uint32_t dims_count,
                               uint64_t buffer_size);
    int ProcessRequestInputsV2(TRITONBACKEND_Request *request, size_t request_index,
                               const std::vector<int> &batch_result,
                               std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                               const std::vector<int> &input_offset);
    int ProcessInputBuffersV2(const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                              const std::vector<int> &batch_result,
                              std::vector<int> &input_offset, std::vector<void *> &indev_buffer_,
                              std::vector<int> &indev_line_size_);
    int AllocateCombinedMemoryV2(ModelState *model_state, std::vector<void *> &indev_buffer_,
                                 std::vector<int> &indev_line_size_, int batch_total);
    int ExtractCombineInputInfoV2(int batch_total, const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                                  const std::vector<int> &batch_result, std::vector<int> &input_offset,
                                  std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_);
    int PrepareOutputBuffersV2(std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outsize,
                               std::vector<int64_t> &outhost_line_size_, int batch_total);
    void FreeHostResourcesV2(std::vector<void *> &outhost_buffer_);

    // ExecuteInferenceCycleV2 的子步骤，拆开以免单个函数过长
    int CopyOneBatchInputsV2(std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                             std::vector<gert::Tensor> &inputs, int exec_batch, int offset);
    int ExecuteGraphAndSyncV2(Scheduler::Instance *instance, std::vector<gert::Tensor> &inputs,
                              std::vector<gert::Tensor> &outputs);
    int CopyOutputsToHostV2(std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                            std::vector<gert::Tensor> &outputs, int exec_batch, int offset);

    int BuildInputTensorV2(size_t input_index, int exec_batch, std::vector<void *> &indev_buffer_, gert::Tensor &tensor,
                           int cycle_count, int instance_offset, std::vector<int> &indev_line_size_,
                           std::vector<void *> &oneBtachDev);
    int PrepareInputTensorsV2(std::vector<int> &indev_line_size_, int exec_batch, int instance_index,
                              int instance_offset, std::vector<void *> &indev_buffer_,
                              std::vector<gert::Tensor> &inputs, int cycle_count,
                              std::vector<void *> &oneBtachDev);
    int ExecuteInferenceCycleV2(Scheduler::Instance *instance, std::vector<void *> &indev_buffer_,
                                std::vector<int> &indev_line_size_, std::vector<void *> &outhost_buffer_,
                                std::vector<int64_t> &outhost_line_size_, std::vector<gert::Tensor> &inputs,
                                std::vector<gert::Tensor> &outputs, int exec_batch, int cycle_count, int instance_index,
                                const std::vector<int> &instance_offset);
    int ExecuteSingleInferenceV2(Scheduler::Instance *instance, int instance_index, int instance_count,
                                 std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                 std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                                 const std::vector<int> &instance_offset, const std::vector<int> &batch_result);
    int ProcessSingleInstanceV2(Scheduler::Instance *instance, int instance_index, int instance_count,
                                std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                                const std::vector<int> &instance_offset, const std::vector<int> &batch_result,

                                int &success_count, int &invalid_count);
    int ExecuteInferenceV2(const std::vector<Scheduler::Instance *> &instances, std::vector<void *> &indev_buffer_,
                           std::vector<int> &indev_line_size_, std::vector<void *> &outhost_buffer_,
                           std::vector<int64_t> &outhost_line_size_, const std::vector<int> &instance_offset,
                           const std::vector<int> &batch_result);
    int ExecuteInferenceParallelV2(const std::vector<Scheduler::Instance *> &instances,
                                   std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                                   std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outhost_line_size_,
                                   const std::vector<int> &instance_offset, const std::vector<int> &batch_result);
    int ProcessCombineRequestV2(const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                                const std::vector<Scheduler::Instance *> &instances,
                                const std::vector<int> &batch_result);

    // ProcessCombineRequestV2 子函数
    int SetInferenceContext(const std::vector<Scheduler::Instance *> &instances);
    int PrepareInferenceData(int batch_total, const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                             const std::vector<int> &batch_result, std::vector<int> &input_offset,
                             std::vector<void *> &indev_buffer_, std::vector<int> &indev_line_size_,
                             std::vector<void *> &outhost_buffer_, std::vector<int64_t> &outsize,
                             std::vector<int64_t> &outhost_line_size_);
    int DispatchInference(const std::vector<Scheduler::Instance *> &instances, std::vector<void *> &indev_buffer_,
                          std::vector<int> &indev_line_size_, std::vector<void *> &outhost_buffer_,
                          std::vector<int64_t> &outhost_line_size_, const std::vector<int> &instance_offset,
                          const std::vector<int> &instance_batch);
    int BuildCombineResponses(const std::vector<TRITONBACKEND_Request *> &batch_tasks,
                              const std::vector<void *> &outhost_buffer_, const std::vector<int> &batch_result,
                              const std::vector<int> &input_offset, const std::vector<int64_t> &outhost_line_size_,
                              RequestTimestamps &timestamps);

    // 每请求耗时统计的辅助方法
    void ResetInstanceComputeEnd(const std::vector<Scheduler::Instance *> &instances);
    void AggregateComputeEnd(const std::vector<Scheduler::Instance *> &instances, RequestTimestamps &timestamps);

private:
    std::map<size_t, size_t> size_by_type_;
    std::map<size_t, ge::DataType> ge_data_trans_;
    // 用于向 Triton 上报每个请求的耗时统计，随 ModelInstanceState 构造传入
    TRITONBACKEND_ModelInstance *model_instance_ = nullptr;
};
}

#endif
