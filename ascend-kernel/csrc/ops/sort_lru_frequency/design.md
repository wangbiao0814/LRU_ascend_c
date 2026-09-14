# sort_lru_frequency 算子设计文档

## 1. 算子接口

### 1.1 函数签名

```cpp
at::Tensor sort_lru_frequency(const at::Tensor &lru_frequency);
```

PyTorch dispatcher schema：

```cpp
m.def("sort_lru_frequency(Tensor lru_frequency) -> Tensor");
```

### 1.2 参数与位域语义

| 名称 | 输入/输出 | Shape | dtype | 描述 | 约束 |
|---|---|---:|---|---|---|
| `lru_frequency` | 输入 | `[bs, 2k]` | `int32` | 每个元素是 packed 32-bit 值 | NPU、二维、连续化后送入 kernel；`bs > 0`、`k > 0` |
| `output` | 输出 | `[bs, 2k]` | `int32` | 每行按 frequency 从大到小排列 | 与输入 device、shape、dtype 一致 |

对任一输入元素 `x`，按位定义：

```text
packed_bits = reinterpret_as_uint32(x)
frequency   = (packed_bits >> 16) & 0xffff       // uint16 语义
id          = packed_bits & 0xffff               // 0 <= id < 2k
```

输出每行 `y` 满足：

```text
frequency(y[i]) >= frequency(y[i + 1])
multiset(y[row]) == multiset(lru_frequency[row])
```

即只改变元素位置，不重编码、不截断、不修改任何 32-bit 原始值。相同 frequency 的元素
相对次序不作保证（非稳定排序）。低 16 位仅作为 payload，不参与排序比较。

由于低 16 位需要表达 `0..2k-1`，接口要求 `2k <= 65536`，即 `k <= 32768`。Kernel
不在设备端逐元素检查低 16 位范围；调用方负责满足该数据契约。

### 1.3 支持的数据类型

- [x] `int32`
- [ ] `float16`
- [ ] `bfloat16`
- [ ] `float32`

本算子是自定义 packed-int32 排序，PyTorch/NumPy 没有同名、同语义接口。正确性参考可写为：

```python
key = torch.bitwise_right_shift(lru_frequency.to(torch.int64) & 0xffffffff, 16)
ref = torch.gather(lru_frequency, 1, torch.argsort(key, dim=1, descending=True))
```

比较结果时，frequency 不相等的元素应逐项一致；frequency 相等时应验证 frequency 单调性与
整行 multiset 保持，而不能依赖稳定次序。

---

## 2. 计算逻辑

### 2.1 实现路径

- [x] AscendC Kernel（Vector Core）
- [ ] CATLASS（无矩阵乘法）
- [ ] ACLNN 封装

选择自定义 AscendC Kernel。原因是输入为 packed int32，目标是按其中一个位域排序并让完整
32-bit payload 随 key 移动；通用 `torch.sort` 无法直接表达这一数据布局，若拆 key 后再按
索引 gather 会增加额外算子和 GM 往返。

目标 SoC 沿用工程当前的 A2/A3 路径（`Ascend910_9382`）。核心 API 为：

- `ShiftRight`：逻辑右移 uint32，提取高 16-bit frequency；
- `Cast`：将 `[0, 65535]` 的 frequency 无损转换为 float32；
- `Sort<float, true>`：UB 内按 key 降序排序，同时搬运 32-bit payload；
- `MrgSort`：对超过 UB 的行做降序有序段归并；
- `Extract`：从 `[key, payload]` 交替记录中拆出 payload。

FP32 可以精确表示所有 uint16 frequency。完整 packed 值从不转换为 FP32 数值，只以
`uint32_t` payload 位模式被 Sort/MrgSort 搬运，所以包括 int32 符号位在内的 32 bit 均保持。

### 2.2 单个 chunk 的 AscendC API 调用序列

设 `L = 2k`，当前 chunk 实际长度为 `actualLen`，按 Sort 的 32 元素粒度得到
`alignedLen = AlignUp(actualLen, 32)`：

```cpp
// packedUb 使用 uint32_t 视图，避免对最高位为 1 的 int32 做算术右移。
Duplicate(keyFp32, -INFINITY, alignedLen);               // padding key
Duplicate(packedUb, static_cast<uint32_t>(0), alignedLen); // padding payload
DataCopyPad(packedUb, inputGm[rowBase + chunkOffset], actualLen);
PipeBarrier<HardEvent::MTE2_V>();

ShiftRight(keyU32, packedUb, static_cast<uint32_t>(16), alignedLen);
// A2/A3 vector Cast 支持 int32 -> float；右移后 bit31 恒为 0，故可安全重解释。
Cast(keyFp32, keyU32.ReinterpretCast<int32_t>(),
     RoundMode::CAST_NONE, alignedLen);

// Sort API 按 score 降序；packedUb 是随 key 移动的 opaque uint32 payload。
Sort<float, true>(recordUb, keyFp32, packedUb, sortTmpUb,
                  alignedLen / 32);
```

尾部 padding key 为 `-inf`，合法 frequency 为非负，因此 padding 必定位于有效元素之后。

这里不直接做 `uint32 -> float` Cast：目标 A2/A3 的 vector Cast 支持矩阵明确提供
`int32 -> float`。逻辑右移后的 key 位于 `[0,65535]`，重解释为 int32 后仍为同一正整数，
再 Cast 到 FP32 完全精确。若当前 CANN 版本的 `ShiftRight` 标量重载签名不同，code-gen
阶段只允许替换为等价的 uint32 vector logical-shift API；禁止用 int32 算术右移，也禁止
把完整 packed 值 Cast 为 float 后再恢复。

### 2.3 三阶段流程

#### 快路径：`numChunks == 1`

```cpp
SortChunk(...);  // 得到 recordUb = [key0,payload0,key1,payload1,...]
Extract(discardKeyUb, sortedPayloadUb, recordUb, alignedLen / 32);
PipeBarrier<HardEvent::V_MTE3>();
DataCopyPad(outputGm[rowBase], sortedPayloadUb.ReinterpretCast<int32_t>(), L);
```

无需自定义 workspace。

#### Phase 1：分块排序

对一行的每个 chunk 调用 `SortChunk`，将有效的 `[key,payload]` 记录顺序写入该行的
`WS_A`。记录长度按有效元素计，不把 padding 写入 workspace。

#### Phase 2：树形归并

每轮将相邻的两个已排序 segment 归并；从左右 segment 各搬入最多 `chunkSize` 个 record，
调用降序 `MrgSort`，将结果写入另一块 workspace。每轮在 `WS_A` 与 `WS_B` 之间交换读写角色：

```text
Round 0: chunks in WS_A
Round 1: WS_A -> WS_B
Round 2: WS_B -> WS_A
...
```

`sortedNum[0:2]` 记录一次 UB 归并对左右输入的消费量，用于推进两侧 GM 偏移；一侧耗尽后
顺序 flush 另一侧剩余记录。奇数尾 segment 直接复制到目标 workspace。每轮末执行
`WaitMte3Done`（或对应 `MTE3_MTE2` 事件同步）后才交换源和目的 workspace。

`MrgSort` 只比较每个 record 的 FP32 key，第二个 32-bit word 作为 payload 原样随 record
移动。最终通过轮次奇偶记录 `finalWsIsA`。

#### Phase 3：提取输出

从最终 workspace 分块读取 `[key,payload]`：

```cpp
DataCopyPad(recordInUb, finalWs[rowOffset * 2], 2 * actualLen);
PipeBarrier<HardEvent::MTE2_V>();
Extract(discardKeyUb, sortedPayloadUb, recordInUb, alignedLen / 32);
PipeBarrier<HardEvent::V_MTE3>();
DataCopyPad(outputGm[rowBase + rowOffset],
            sortedPayloadUb.ReinterpretCast<int32_t>(), actualLen);
```

这里 `discardKeyUb` 仅为满足 Extract 接口，不写回 GM。

---

## 3. Tiling 策略

### 3.1 Tiling 参数结构体

```cpp
struct SortLruFrequencyTilingData {
    int64_t batchSize;          // bs
    int64_t sortLength;         // L = 2k
    int64_t usedCoreNum;        // v1 中恒等于 batchSize

    int64_t formerNum;          // 保留通用行切分字段；恒等于 batchSize
    int64_t formerRows;         // 恒等于 1
    int64_t tailNum;            // 恒等于 0
    int64_t tailRows;           // 恒等于 0

    int64_t chunkSize;          // 每次 Sort/MrgSort/Extract 的最大元素数
    int64_t numChunks;          // ceil(sortLength / chunkSize)
    int64_t ubSizeBytes;        // 平台查询值，用于诊断
    int64_t workspacePerRow;    // numChunks>1 时为 16*sortLength bytes
};
```

Host 使用平台接口获取 `AIV_CORE_NUM` 和 UB 大小，不硬编码 40 核或 192KB。

### 3.2 Block 级：一行一个 AIV task

本设计严格落实“一行分配给一个 AIV core/task”：

```cpp
TORCH_CHECK(batchSize <= aivCoreNum,
            "sort_lru_frequency: batch size must not exceed AIV core count");

blockDim   = batchSize;
rowIndex   = AscendC::GetBlockIdx();
rowBase    = rowIndex * sortLength;
formerNum  = batchSize;
formerRows = 1;
tailNum    = 0;
tailRows   = 0;
```

不对同一行做跨核拆分，不需要 atomic 或核间同步。该约束也意味着当前 v1 不接受
`bs > AIV_CORE_NUM`；若未来需要支持更大 batch，可以改成每核 stride 多行，但那不再是
本需求指定的严格“一核一行”。按整行切分时，行首未必 512B 对齐；这是 shape stride 的
自然结果，正确性依赖 `DataCopyPad`，而不是为每行在输入 Tensor 中插入 padding。

核间验证：

```text
formerNum * formerRows + tailNum * tailRows == batchSize
batchSize == blockDim
每个 blockIdx 只读写 rowIndex 对应的完整行
```

### 3.3 UB 级：chunkSize

排序与归并依赖相同 chunkSize，不启用 double buffer。MrgSort 需要同时持有两侧输入与
最多 `2 * chunkSize` 个输出 record，盲目 double buffer 会显著压缩 chunkSize 并增加
归并轮数。

令 `CS = chunkSize`，所有 buffer 均用 `TBuf<TPosition::VECCALC>`，按生命周期复用：

| Buffer | 大小（byte） | 数量 | 用途 |
|---|---:|---:|---|
| `inBuf1` | `CS * 2 * 4` | 1 | Phase 1 的 key/payload staging；Phase 2 左侧 records；Phase 3 输入 records |
| `inBuf2` | `CS * 2 * 4` | 1 | Phase 2 右侧 records |
| `outBuf1` | `CS * 4 * 4` | 1 | Sort/MrgSort 输出，最大容纳 `2*CS` 个 records；Phase 3 key 输出 |
| `outBuf2` | `CS * 4` | 1 | Phase 1 packed payload；Phase 3 排序后 payload |
| `tmpBuf` | `CS * 3 * 4` | 1 | keyU32 暂存及 Sort 临时空间（生命周期不重叠） |
| **总计** | **`CS * 48`** | - | **bufferCoefficient = 48 byte/element = 12 个 FP32 slot** |

说明：code-gen 阶段必须调用目标平台的 `GetSortTmpSize` 校核 `tmpBuf >= sortTmpBytes`；若
查询结果大于 `CS*12`，应将总 UB 公式中的 tmp 项替换为查询值并重新缩小 CS，不能越界。

为 pipe 元数据和平台差异保留 8KB：

```cpp
constexpr int64_t UB_RESERVE_BYTES = 8 * 1024;
int64_t usableUb = ubSizeBytes - UB_RESERVE_BYTES;
int64_t maxChunk = usableUb / 48;
maxChunk = (maxChunk / 32) * 32;             // Sort repeat 对齐
TORCH_CHECK(maxChunk >= 32, "insufficient UB");

if (sortLength <= maxChunk) {
    chunkSize = AlignUp(sortLength, 32);
} else {
    chunkSize = maxChunk;
}
numChunks = DivUp(sortLength, chunkSize);
```

在示例 `UB=192KB` 下：

```text
usableUb = 188416 B
maxChunk = AlignDown(floor(188416 / 48), 32) = 3904
UB 使用 = 3904 * 48 = 187392 B <= 188416 B
```

额外约束：

- `chunkSize % 32 == 0`；
- `actualLenAligned = AlignUp(actualLen, 32) <= chunkSize`；
- `actualLenAligned / 32` 不超过当前 CANN Sort 的 repeat 上限；
- 所有 buffer 起点与大小按 32B 对齐；
- 尾块只把 `actualLen` 个 payload 写回 GM，padding 不可外泄。

---

## 4. Workspace

### 4.1 自定义 workspace

每个 record 为 8B：4B FP32 key + 4B opaque payload。多 chunk 时每行需要两个 ping-pong
区域：

```text
WS_A per row = sortLength * 8 B
WS_B per row = sortLength * 8 B
customWorkspacePerRow = sortLength * 16 B
customWorkspaceBytes  = batchSize * sortLength * 16 B
```

Kernel 偏移：

```cpp
int64_t rowWsBase = blockIdx * workspacePerRow;
wsA.SetGlobalBuffer(workspace + rowWsBase, sortLength * 2);            // float words
wsB.SetGlobalBuffer(workspace + rowWsBase + sortLength * 8,
                    sortLength * 2);
```

当 `numChunks == 1` 时 `customWorkspaceBytes = 0`，Sort 后直接 Extract 到输出。

### 4.2 框架 workspace

若工程启动宏要求保留系统 workspace，则总申请量为：

```cpp
totalWorkspaceBytes = SYSTEM_WORKSPACE_SIZE + customWorkspaceBytes;
```

自定义区域从 `workspace + SYSTEM_WORKSPACE_SIZE` 开始。`SYSTEM_WORKSPACE_SIZE` 使用项目
统一定义（通常 16MB），不可与上述排序 workspace 重叠。Tiling data 由 launch 参数或框架
tiling buffer 传入，不计入排序数据区。

---

## 5. Kernel 端实现要点

### 5.1 Init

1. `blockIdx >= batchSize` 时立即返回（防御性检查）。
2. 绑定输入/输出 GM，总元素数均为 `batchSize * sortLength`。
3. 计算 `rowBase = blockIdx * sortLength`。
4. 按 UB 表初始化五个单 buffer `TBuf`，不得开启 double buffer。
5. `numChunks > 1` 时绑定该行私有的 `WS_A/WS_B`。

### 5.2 Process

```cpp
__aicore__ inline void Process()
{
    if (numChunks == 1) {
        SortChunkAndWriteOutput();
        return;
    }

    SortAllChunksToWsA();
    bool finalWsIsA = TreeMergeWsAAndWsB();
    ExtractPayloadToOutput(finalWsIsA);
}
```

### 5.3 同步

- GM -> UB 后：`MTE2_V`；
- `ShiftRight/Cast` 到 `Sort`：同属 Vector 流，按 API 要求插入 `V_V` 事件；
- UB -> workspace/output 前：`V_MTE3`；
- workspace 一轮写完后、下一轮读之前：`MTE3_MTE2` 或 `WaitMte3Done`；
- 复用输出 UB 前：`MTE3_V`；
- 不使用 `PIPE_ALL`；
- 不使用业务元素级 `GetValue/SetValue`。

### 5.4 int32 位保持

所有搬运接口以 4B word 工作，必要时只做 `ReinterpretCast<uint32_t>()`；禁止：

- 将完整 packed int32 Cast 为 float 再 Cast 回 int32；
- 对 signed int32 使用算术右移提取 frequency；
- 在归并 workspace 中只保存 key 而丢失 payload；
- 使用排序后的 index 在 GM 做逐元素随机读取。

---

## 6. Host 端检查与错误条件

Host 必须检查：

```cpp
TORCH_CHECK(lru_frequency.device().type() == at::DeviceType::PrivateUse1, ...);
TORCH_CHECK(lru_frequency.scalar_type() == at::kInt, ...);
TORCH_CHECK(lru_frequency.dim() == 2, ...);
TORCH_CHECK(lru_frequency.size(0) > 0, ...);
TORCH_CHECK(lru_frequency.size(1) > 0 && lru_frequency.size(1) % 2 == 0, ...);
TORCH_CHECK(lru_frequency.size(1) <= 65536, ...);
TORCH_CHECK(lru_frequency.size(0) <= aivCoreNum, ...);
```

输入非 contiguous 时，Host 创建 `contiguous()` 副本；输出使用 `empty_like(contiguousInput)`。
`sortLength * batchSize`、workspace 大小和 byte offset 均用 int64 并做溢出检查。由于不读取
输入内容到 Host，低 16 位范围是调用方前置条件，不在同步路径中动态验证。

---

## 7. 性能设计

- **并行性**：`bs` 行完全独立，每行一个 AIV task，无 atomic、无跨核同步。
- **访存**：单 chunk 时输入读一次、输出写一次；多 chunk 时增加 workspace 的分块写入和
  `ceil(log2(numChunks))` 轮 ping-pong 归并。
- **计算特征**：小行主要受启动与 DMA 延迟影响；大行主要受 MrgSort 和 workspace 带宽影响。
- **UB 利用**：48B/element 的统一 CS 最大化每次归并长度，减少 chunk 数与归并轮数。
- **流水策略**：排序归并路径不开 double buffer；收益低于由更大 CS 减少归并轮数的收益。
- **特例优化**：`L<=chunkSize` 绕过 workspace 与 MrgSort。

---

## 8. 测试与验收

### 8.1 CPU reference

```python
def unpacked_frequency(x):
    return torch.bitwise_right_shift(x.to(torch.int64) & 0xffffffff, 16)

def check_result(x, y):
    x_key = unpacked_frequency(x)
    y_key = unpacked_frequency(y)
    assert torch.all(y_key[:, :-1] >= y_key[:, 1:])
    for xr, yr in zip(x.cpu().tolist(), y.cpu().tolist()):
        assert sorted(xr) == sorted(yr)  # multiset/完整 packed int32 保持
```

### 8.2 必测 case

- `bs`: `1`、`min(3, AIV_CORE_NUM)`、`AIV_CORE_NUM`；
- `2k`: `2`、`32`、`33`、`chunkSize-1`、`chunkSize`、`chunkSize+1`、`65536`；
- frequency：全不同、全部相同、大量重复、`0`、`65535`；
- packed int32：最高位为 1（从 C++/NumPy 构造后以 int32 解释）、低位为 `0` 与 `2k-1`；
- 尾块长度：1、31、32、33；
- 非 contiguous 二维 view（验证 Host contiguous 路径）；
- 错误输入：非 int32、非二维、奇数尾维、空维、`2k>65536`、`bs>AIV_CORE_NUM`。

对重复 frequency，测试只检查 frequency 降序与原始 int32 multiset 一致，不要求与
`torch.argsort(stable=True)` 的等频顺序相同。

### 8.3 DoD

- [ ] NPU 输出每行 frequency 单调不增；
- [ ] 输出每行的完整 int32 bit pattern multiset 与输入一致；
- [ ] 单 chunk、尾 chunk、多轮归并均通过；
- [ ] sanitizer/越界检查通过，padding 不写出；
- [ ] 无业务元素级 Scalar `GetValue/SetValue`；
- [ ] `bs` 个 block 与 `bs` 行一一对应；
- [ ] UB 查询值、Sort 临时空间和 workspace 公式在 Host 端校验；
- [ ] 与 CPU reference 随机测试至少 100 组；
- [ ] 性能基准分别覆盖单 chunk 与多 chunk。

---

## 9. 实现文件检查清单

- [ ] `csrc/ops/sort_lru_frequency/CMakeLists.txt`
- [ ] `csrc/ops/sort_lru_frequency/op_host/sort_lru_frequency.cpp`
- [ ] `csrc/ops/sort_lru_frequency/op_kernel/sort_lru_frequency.cpp`
- [ ] `csrc/ops.h` 增加函数声明
- [ ] `csrc/register.cpp` 增加 schema 与 PrivateUse1 注册
- [ ] `tests/test_sort_lru_frequency.py` 增加 reference、边界和随机测试
- [ ] `tests/benchmark_sort_lru_frequency.py` 增加单 chunk/多 chunk benchmark

后续由 `ascendc-operator-code-gen` 按本文档生成实现。生成代码前应以目标 CANN 头文件确认
`ShiftRight`、`Sort`、`MrgSort`、`Extract` 的具体重载签名，并保持本文的 uint32 payload
位保持语义、UB 上限和一核一行约束不变。

官方 API 核对依据：Ascend C `ShiftRight` 对 uint32 执行逻辑右移；A2/A3 `Cast` 支持
int32 到 float；`Sort` 的 float score 与 uint32 index/payload 组成 8B record，接口按 score
降序排列。具体链接见交付说明中的官方资料。
