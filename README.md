# micro-ggml 架构设计详解

## 阅读指南

这篇文章**不是**代码文档，而是**设计思想**的讲解。

我会从零开始——假设你对张量计算库没有任何概念——一步步推导出 micro-ggml 为什么被设计成现在这样。每一节都回答一个问题：**"为什么需要这个东西？"**，然后再解释它是什么。

读完你会理解：
- 为什么表示计算的代码和实际计算的代码要分开
- 为什么不用每次 `malloc`，而要搞个内存池
- "计算图"到底解决了什么问题
- 图复用为什么是 LLM 推理的关键优化

建议**不要跳读**，因为每一节的概念都是下一节的前提。

---

## 第一章：从一个天真想法出发

### 1.1 假设你要算一个简单的神经网络

假设你有一个最简单的"神经元"：

```
输出 = relu( w·x + b )
```

其中：
- **x** 是输入，比如 `[3.0, 4.0]`（2 个数字）
- **w** 是权重，比如 `[[1, 0], [0, 1]]`（2×2 矩阵）
- **b** 是偏置，比如 `[1.0, -1.0]`（2 个数字）
- **relu** 的意思是"把负数变成 0"

如果让你写一段 C 代码直接算这个，你会怎么写？

```c
// 天真的写法——直接算
float x[2]   = {3.0, 4.0};
float w[4]   = {1.0, 0.0, 0.0, 1.0};  // 2×2 矩阵，按行平铺
float b[2]   = {1.0, -1.0};
float wx[2];   // w·x 的结果
float out[2];  // 最终输出

// 第 1 步：矩阵乘法 wx = w·x
for (int i = 0; i < 2; i++) {
    wx[i] = 0;
    for (int j = 0; j < 2; j++) {
        wx[i] += w[i*2 + j] * x[j];
    }
}

// 第 2 步：加法 wx + b
float wx_b[2];
for (int i = 0; i < 2; i++) {
    wx_b[i] = wx[i] + b[i];
}

// 第 3 步：ReLU
for (int i = 0; i < 2; i++) {
    out[i] = wx_b[i] > 0 ? wx_b[i] : 0;
}
```

这能工作。但问题来了——

### 1.2 当模型变复杂时，天真的写法有什么问题？

如果模型变成：
```
输出 = softmax( W3 × relu( W2 × relu( W1 × x + b1 ) + b2 ) + b3 )
```

而且有 32 层，每层 4096 维，权重文件 4 GB... 你还能"直接写一行行 C 代码"吗？

**三个根本困难**：

| 困难 | 具体表现 |
|------|---------|
| **形状太多** | 每层的输入输出形状不同（4096→4096、4096→1024...），没法写死 |
| **操作太多** | 矩阵乘法、加法、ReLU、Softmax、LayerNorm... 组合爆炸 |
| **要复用** | 生成对话时，每生成一个 token 都要把整层网络跑一遍，如果每次都"重写一遍代码"是不可能的 |

所以我们的目标就明确了：**需要一个系统，能够——**

> 1. 用统一的方式描述任意形状的数据（输入、权重、中间结果）
> 2. 用统一的方式描述对数据的操作（矩阵乘法、加法、ReLU...）
> 3. 把操作串起来形成"流水线"
> 4. 流水线建好后，换输入数据但流水线本身不用重建

这就是 micro-ggml 要解决的全部问题。下面我们一步步来看怎么解决。

---

## 第二章：第一步 — 统一描述"数据"（引入 Tensor）

### 2.1 所有数据都可以用"形状 + 数据块"来描述

```
输入 x:    形状 = [2, 1]（2列1行）, 数据 = [3.0, 4.0]
权重 w:    形状 = [2, 2]（2列2行）, 数据 = [1.0, 0.0, 0.0, 1.0]
偏置 b:    形状 = [2, 1]（2列1行）, 数据 = [1.0, -1.0]
中间结果 wx: 形状 = [2, 1]（2列1行）, 数据 = 现在还不知道（还没算）
```

不管是什么数据——输入、权重、中间结果——都可以用这两个属性描述：**形状** 和 **数据块**。

### 2.2 于是我们定义了 `mg_tensor`

```c
typedef struct mg_tensor {
    int     ne[4];     // 形状：各维度有多少个元素（number of elements）
    size_t  nb[4];     // 步长：在某个维度上走一步需要多少字节（number of bytes）
    void *  data;      // 指向实际的内存块
    // ... 后面还会加更多字段
} mg_tensor;
```

**为什么形状用数组而不用分开的变量？**

因为不同数据可能有不同的维度数：
- 标量：1 维 — `ne = [1]`
- 向量：1 维 — `ne = [768]`
- 矩阵：2 维 — `ne = [768, 32]`
- 3D 张量：3 维 — `ne = [128, 32, 4]`

用一个数组可以统一处理所有情况。未使用的维度默认值为 1。

**`nb[]` 又是干什么的？**

`ne` 说了"有多少个元素"，但没说"元素在内存里怎么排列的"。

```
对于 ne=[3, 2] 的矩阵（3列2行）：

布局 A（行优先，GGML 的方式）:
  内存: [a, b, c, d, e, f]
  含义: 第0行=[a,b,c], 第1行=[d,e,f]
  nb[0]=4 (列步长=sizeof(float))
  nb[1]=12 (行步长=3×4=12)

布局 B（列优先，Fortran 的方式）:
  内存: [a, d, b, e, c, f]
  含义: 第0列=[a,d], 第1列=[b,e], 第2列=[c,f]
  nb[0]=8 (列步长不同)
  nb[1]=4 (行步长不同)
```

`nb[]` 告诉了我们在内存里怎么"走"。一个重要的结果是：**改 nb[] 而不改 data 就能实现转置、变形等操作**——这就是"零拷贝"的基础。

### 2.3 但还需要更多——张量不只是"数据容器"

一个张量怎么知道自己的数据是怎么来的？是从文件加载的（权重）？还是计算出来的（中间结果）？如果计算出来的，是怎么算的？

这就是为什么 mg_tensor 还需要这些字段：

```c
typedef struct mg_tensor {
    // === 描述形状和数据的字段（上一节已讲） ===
    int     ne[4];      // 形状
    size_t  nb[4];      // 步长
    void *  data;       // 数据指针
    enum mg_type type;  // 数据类型（F32/F16...）

    // === 描述"我是怎么来的"的字段（本节新增） ===
    enum mg_op op;                   // 我是什么运算的结果
    struct mg_tensor * src[4];       // 我的输入是哪几个张量
    char name[32];                   // 名字（调试用）
} mg_tensor;
```

这三个新增字段的含义：

- **`op`**：记录"我是通过什么运算产生的"。如果 `op = MG_OP_NONE`，说明我是"叶子节点"——数据来自外部（比如模型文件加载的权重、用户输入的向量），不需要计算。
- **`src[]`**：记录"我的输入是谁"。加法节点有 2 个输入（`src[0]` 和 `src[1]`），ReLU 节点只有 1 个输入（`src[0]`），权重张量有 0 个输入。
- **`name`**：纯粹调试用，可以给张量起名如 `"wx"`、`"wx+b"`。

**关键洞察**：一个 mg_tensor 同时扮演两个角色——

```
角色 1：数据容器
  "我的形状是 [2,1]，数据在 data 指向的地址"

角色 2：计算图中的节点
  "我是 src[0] 和 src[1] 通过 ADD 操作计算出来的"
```

这就是 GGML 最大的设计创新：**张量 = 数据 + 计算节点**。在 PyTorch 里你需要 `Tensor` + `Function` 两套东西，在 GGML 里一个结构体就搞定了。

---

## 第三章：第二步 — 批量管理张量的内存（引入 Arena Allocator）

### 3.1 问题：100 个张量，难道 malloc 100 次？

一个简单的神经网络 `relu(w*x+b)` 就需要创建 6 个张量（w, x, b, wx, wx+b, out）。真实模型有几十亿参数，每次推理创建几千个中间结果张量。

如果每个张量都单独 `malloc` / `free`：
- **性能差**：malloc 本身有开销（找空闲块、维护 free list）
- **容易泄漏**：哪个张量该释放？谁来释放？
- **无法批量优化**：数据不连续，cache 不友好

### 3.2 解决方案：所有张量在一大块连续内存里分配

思路很简单：**一次 malloc 一大块内存，所有张量在这块内存里顺序分配**。

```
mem_buffer (一次 malloc 1MB):
┌──────────┬─────────┬──────────┬────────┬──────────┬─────────┐
│ 张量 #1  │ 它的数据 │ 张量 #2  │ 它的数据│ 张量 #3  │ 它的数据 │ ...
│(结构体)  │(float值)│(结构体)  │(float值)│(结构体)  │(float值)│
└──────────┴─────────┴──────────┴────────┴──────────┴─────────┘
            ↑ 紧挨着               ↑ 紧挨着
```

"分配"就是把尾指针往后移动：

```c
// 每次"分配"只需要：
result = mem_buffer + used;   // 从当前位置开始
used += size;                 // 尾指针后移
```

而"释放"就是把整个 mem_buffer 一起 free。

这就是 **Arena Allocator（竞技场分配器）**：
- 分配 O(1)，只是指针加法
- 释放 O(1)，整块一起 free
- 数据紧密排列，cache 友好
- 无法单独释放某个张量的结构体（但 Arena 只管结构体和权重数据，这些本来就不需要单独释放；中间结果的数据由 Galloc 管理，Galloc 是支持单独释放的——参见第七章）

### 3.3 在 micro-ggml 中对应 `mg_context`

```c
typedef struct mg_context {
    size_t mem_size;     // 内存池总大小
    void * mem_buffer;   // 指向 malloc 出的大块内存
    size_t used;         // 已经用了多少字节 ← 这就是"尾指针"
    bool   no_alloc;     // 是否跳过数据部分的分配（后面会解释）
} mg_context;
```

创建张量的核心代码：

```c
// 在内存池里分配一个张量：
// 1. 计算需要多少空间（结构体大小 + 数据大小）
size_t obj_size = sizeof(mg_tensor) + data_size;

// 2. 在内存池中分配（就是移动尾指针！）
mg_tensor * result = (mg_tensor *)(mem_buffer + ctx->used);
ctx->used += obj_size;

// 3. 数据紧跟在结构体后面
result->data = (void *)(result + 1);  // result+1 = 结构体后面一个字节
```

### 3.4 `no_alloc` 标志是什么？

在某些场景下，我们只想创建张量的"壳子"（结构体本身），不想在内存池里分配数据空间：

- **叶子节点（权重、输入数据）**：`no_alloc = false`，数据直接存在结构体后面，可以立即 `mg_set_f32_1d()` 写入
- **中间结果节点（wx, wx+b, out）**：`no_alloc = true`，data 暂时为 NULL。为什么？因为在真实 GGML 中，中间结果的数据不是存放在"模型 ctx"里，而是放在一个独立的"compute buffer"里（由 scheduler 管理，可能是 GPU 显存）

**micro-ggml 的做法**：中间结果的数据不在 Arena 里分配，而是由 `mg_galloc`（图级分配器）在执行时动态管理——分配、用完后自动回收、后续节点复用。这在第七章会详细讲。

---

## 第四章：第三步 — 分离"描述计算"和"执行计算"（延迟执行）

### 4.1 问题：为什么不能 `mg_add` 直接算？

回到开头的例子：

```c
wx    = mg_add(graph_ctx, w, x);      // ← 这时候直接算？
wx_b  = mg_add(graph_ctx, wx, b);     // ← 这时候直接算？
out   = mg_relu(graph_ctx, wx_b);     // ← 这时候直接算？
```

如果 `mg_add` 调用时就立刻执行加法，那 `wx` 立刻就有值了。这不好吗？

**不好。因为在实际推理中，你希望图的"形状"固定，但"输入数据"可以换**。

想象生成对话：
```
第 1 步：输入是 "你好"，跑一遍网络 → 得到 "！"
第 2 步：输入是 "你好！"，跑一遍网络 → 得到 "我"
第 3 步：输入是 "你好！我"，跑一遍网络 → 得到 "是"
...
```

网络的**结构**（32 层 × 每层 4 个矩阵乘法）完全没变，变的只是**输入的 token**。

如果你每次都要"重新构建网络"，开销太大了。但如果网络构建和计算是分开的，你就可以：**构建一次 → 执行 N 次**。

### 4.2 怎么实现：mg_add 只"贴标签"

```c
mg_tensor * mg_add(mg_context * ctx, mg_tensor * a, mg_tensor * b) {
    // 创建新张量（只有结构体，data = NULL）
    mg_tensor * result = mg_new_tensor_impl(ctx, a->type, dims, a->ne);

    // ★ 只贴标签，不计算！
    result->op     = MG_OP_ADD;     // "我是加法"
    result->src[0] = a;             // "第一个输入是 a"
    result->src[1] = b;             // "第二个输入是 b"
    // result->data = NULL           // 还没算！

    return result;
}
```

此时 `result` 的状态：

```
result = {
    .ne     = [2, 1],        // 形状和 a 一样
    .data   = NULL,           // ★ 还没算！
    .op     = MG_OP_ADD,      // 贴了标签
    .src[0] = → a,            // 指向输入 a
    .src[1] = → b,            // 指向输入 b
}
```

### 4.3 真正的计算发生在 `mg_graph_compute`

```c
void mg_graph_compute(mg_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; i++) {
        mg_tensor * node = gf->nodes[i];

        if (node->op == MG_OP_NONE) continue;  // 叶子节点跳过

        // 到了这里才真正分配数据空间和计算！
        if (node->data == NULL)
            node->data = malloc(需要的大小);   // 天真的做法；第七章会用 Galloc 取代

        switch (node->op) {
            case MG_OP_ADD:
                // 从 src[0]->data 和 src[1]->data 读数据
                // 算加法
                // 写入 node->data
                break;
            // ...
        }
    }
}
```

**这就是"延迟执行"（Deferred Execution）**：构建时只贴标签（设置 op 和 src），执行时才真正跑 `for` 循环。

---

## 第五章：第四步 — 把贴了标签的张量串成流水线（计算图）

### 5.1 贴完标签后，我们得到了一堆互相引用的张量

```
w:     op=NONE,  src=[]
x:     op=NONE,  src=[]
b:     op=NONE,  src=[]
wx:    op=MUL_MAT, src=[w, x]          ← wx 引用了 w 和 x
wx_b:  op=ADD,     src=[wx, b]         ← wx_b 引用了 wx 和 b
out:   op=RELU,    src=[wx_b]          ← out 引用了 wx_b
```

通过 `src[]` 指针，这些张量形成了一个**有向无环图（DAG）**：

```
w ──┐
     ├──→ wx ──→ wx_b ──→ out
x ──┘          ↗
              /
          b ─┘
```

### 5.2 但执行时需要"顺序"——先算谁后算谁？

你不能先算 `wx_b` 再算 `wx`——因为 `wx_b` 的输入（`wx`）还没算出来。

需要**拓扑排序**：确保每个节点执行时，它的所有输入都已经准备好了。

### 5.3 mg_visit — 拓扑排序的实现

核心函数只有 15 行（`micro_ggml.c:287-303`）：

```c
static void mg_visit(mg_tensor * node, mg_tensor ** visited, int * n_visited) {
    // === 第 1 步：去重 ===
    // 同一个张量可能被多个下游引用（比如 b 被两个节点引用），
    // 如果重复加入列表就乱了
    for (int i = 0; i < *n_visited; i++) {
        if (visited[i] == node) return;   // 已经排过了，跳过
    }

    // === 第 2 步：递归访问所有输入（先保证输入在前面） ===
    // "先处理输入，后加自己"——这是拓扑排序的核心逻辑
    for (int i = 0; i < MG_MAX_SRC; i++) {
        if (node->src[i] != NULL) {
            mg_visit(node->src[i], visited, n_visited);
        }
    }

    // === 第 3 步：输入都处理完了，最后加自己 ===
    // 此时所有 src[] 都已经在前面了
    visited[*n_visited] = node;
    (*n_visited)++;
}
```

### 5.4 手动追踪一次 `mg_visit`

以我们的图为例：

```
图结构:
  out:   src = [wx+b]            1 个输入
  wx+b:  src = [wx, b]           2 个输入
  wx:    src = [w, x]            2 个输入
  w:     src = []                叶子，无输入
  x:     src = []                叶子，无输入
  b:     src = []                叶子，无输入
```

调用 `mg_visit(out, visited, &n)`（初始 `n=0, visited=[]`）：

```
mg_visit(out):                         ← n=0, visited=[]
  out 不在 visited ✓
  out->src[0] = wx+b →
    mg_visit(wx+b):                    ← n=0
      wx+b 不在 visited ✓
      wx+b->src[0] = wx →
        mg_visit(wx):                  ← n=0
          wx 不在 visited ✓
          wx->src[0] = w →
            mg_visit(w):               ← n=0
              w 不在 visited ✓
              w->src 全是 NULL → 跳过循环
              visited[0] = w, n=1     ← 第 ① 个：叶子
          wx->src[1] = x →
            mg_visit(x):               ← n=1
              x 不在 visited ✓
              x->src 全是 NULL → 跳过循环
              visited[1] = x, n=2     ← 第 ② 个：叶子
          wx 的输入全处理完了 →
          visited[2] = wx, n=3        ← 第 ③ 个：中间节点
      wx+b->src[1] = b →
        mg_visit(b):                   ← n=3
          b 不在 visited ✓
          b->src 全是 NULL → 跳过循环
          visited[3] = b, n=4         ← 第 ④ 个：叶子
      wx+b 的输入全处理完了 →
      visited[4] = wx+b, n=5          ← 第 ⑤ 个：中间节点
  out 的输入全处理完了 →
  visited[5] = out, n=6               ← 第 ⑥ 个：根
```

**最终结果**：`visited = [w, x, wx, b, wx+b, out]`

关键性质：对于任意节点，它的所有 `src[]` 都在数组里它前面的位置。比如 `wx+b` 的输入是 `wx` 和 `b`，它们在数组里分别是第 ③ 和第 ④ 个，都在 `wx+b`（第 ⑤ 个）之前。

### 5.5 计算图 = 排序后的节点数组

```c
typedef struct mg_cgraph {
    int n_nodes;              // 有几个节点
    mg_tensor ** nodes;       // 排好序的节点数组
} mg_cgraph;
```

`mg_build_forward()` 调用 `mg_visit()` 收集所有节点，填入 `gf->nodes[]`。执行时按数组顺序逐个处理——因为拓扑排序保证了"输入一定在前面"，所以每个节点执行时它的数据一定已经算好了。

---

## 第六章：第五步 — 图复用（GGML 最重要的优化）

### 6.1 回到 LLM 推理场景

生成对话时，每生成一个 token 都要跑一遍网络。网络结构完全一样，只是输入数据（token）不同。

如果按"天真的方式"，每次都要：

```
构建图 → 拓扑排序 → 执行 → 销毁图
构建图 → 拓扑排序 → 执行 → 销毁图
构建图 → 拓扑排序 → 执行 → 销毁图
...（生成 1000 个 token 就要搞 1000 次！）
```

### 6.2 延迟执行的天才之处

因为我们把"构建图"和"执行图"分开了，所以可以：

```
第 1 次：构建图 → 拓扑排序 → 执行（输入="你好"）
第 2 次：直接执行！（只改了输入张量的数据）
第 3 次：直接执行！
...
第 N 次：直接执行！
```

**图的结构体（op, src[], ne[], nb[]）没变，变的只是叶子节点 data 指向的内容**。

```
第 1 次执行：x->data = [3.0, 4.0] → out->data = [4.0, 3.0]
第 2 次执行：x->data = [100.0, 200.0] → out->data = [101.0, 199.0]
             ↑ 只改输入           ↑ 输出自动更新！
             (图本身没重建)        (因为加法用的还是 a->data 和 b->data)
```

在 micro-ggml 的 `test.c` 里这就是测试 2——图复用只用了 3 行代码：

```c
// 第 1 次执行
mg_build_forward(gf, result);
mg_graph_compute(gf, galloc);           // → [5, 7, 9]

// 图复用——只改数据，不重建图！
mg_set_f32_1d(a, 0, 100.0f);   // 只改叶子节点
mg_set_f32_1d(b, 0, 10.0f);
mg_graph_compute(gf, galloc);           // → [110, 220, 330]  同一张图！
```

---

## 第七章：第六步 — Galloc：中间结果的内存复用

### 7.1 图结构可以复用，但中间结果的内存呢？

第六章讲了"图结构不变，只改输入数据就能重复执行"。但这只解决了**计算图元数据**（张量结构体）的重用。中间结果的数据呢？

看第六章的代码，每次 `mg_graph_compute()` 都要重新分配中间结果的内存：

```
第 1 次执行：malloc(wx的数据) → malloc(wx+b的数据) → malloc(out的数据)
第 2 次执行：malloc(wx的数据) → malloc(wx+b的数据) → malloc(out的数据)
              ↑ 又分配了一遍同样的内存
```

对于一个只有 3 个中间节点的简单网络，这无所谓。但对于真实 LLM（287 个中间节点、每次 decode 都要跑一遍），每次都 malloc/free 的开销是致命的。

**而且还有一个更根本的问题**：不是所有中间结果都需要一直保留。有些中间结果算完就可以扔了。

### 7.2 哪些中间结果可以"扔"？

回忆我们的计算图：

```
节点 [w] → [x] → [wx] → [b] → [wx+b] → [out]
                   ↑            ↑
               w·x 的结果      wx+b 的结果
```

执行顺序是拓扑排序的。当执行到节点 `wx+b` 时：
- `wx+b` 需要读 `wx` 的数据和 `b` 的数据
- 但算完之后呢？`wx` 的数据**再也用不到了**——因为 `out` 只需要 `wx+b`，不需要 `wx`

同理，当 `out` 算完之后，`wx+b` 的数据也没人需要了。

**关键洞察**：如果算完就释放，后续节点的分配就能**复用同一块内存**。

```
时间线 →
节点 wx:    分配 [8字节]  ┐  wx 使用中
节点 wx+b:  分配 [8字节]  │  wx+b 使用中
            ★ 释放 wx      │  wx 已释放 → 8 字节空闲！
节点 out:   分配 [8字节] ──┘ ← 直接复用 wx 的 8 字节空间！
```

最理想的情况下，无论图有多深，**compute buffer 的大小只需要等于"同时存活的"中间结果之和**，而不是所有中间结果之和。

### 7.3 怎么实现：use_count（引用计数） + 空闲链表

**第 1 步：计算每个张量的 use_count**

在计算图执行之前，统计每个张量被多少下游节点引用：

```c
for (遍历所有节点) {
    for (遍历 node 的所有 src[]) {
        src->use_count++;  // src 多了一个"消费者"
    }
}
```

对于 `[w, x, wx, b, wx+b, out]`：
```
w:     use_count=1  (被 wx 引用)
x:     use_count=1  (被 wx 引用)
wx:    use_count=1  (被 wx+b 引用)
b:     use_count=1  (被 wx+b 引用)
wx+b:  use_count=1  (被 out 引用)
out:   use_count=0  (最终输出，无人引用)
```

**第 2 步：执行时维护引用计数**

```c
for (遍历拓扑排序后的节点) {
    // 1. 用 Galloc 分配当前节点的输出内存
    node->data = mg_galloc_alloc(galloc, size);

    // 2. 执行计算
    mg_compute_forward_xxx(node->src[], node->data);

    // 3. ★ 引用计数回收
    for (遍历 node 的所有 src[]) {
        src->use_count--;
        if (src->use_count == 0 && src->data != NULL) {
            // 没人需要了，释放回 Galloc！
            mg_galloc_free(galloc, src->data);
            src->data = NULL;
        }
    }
}
```

**执行过程追踪**：

```
初始: 所有 use_count 已统计
      所有 data ≠ NULL 的叶子节点标记为 data_owned=true

节点 wx:
  alloc(wx, 8B) → wx->data = offset_0
  计算 wx = w × x
  w->use_count → 0? w 是叶子(data_owned=false), 不释放
  x->use_count → 0? x 是叶子(data_owned=false), 不释放

节点 wx+b:
  alloc(wx+b, 8B) → wx+b->data = offset_8  (offset_0 还占着)
  计算 wx+b = wx + b
  wx->use_count → 0! wx->data_owned=true → ♻ 释放(offset_0, 8B)
  b->use_count → 0? 叶子, 不释放

节点 out:
  alloc(out, 8B) → best-fit 找到 offset_0(8B) 刚好 → ★ 复用！
  计算 out = relu(wx+b)
  wx+b->use_count → 0 → ♻ 释放(offset_8, 8B)
```

### 7.4 Galloc 的实现

Galloc 内部维护了一个**空闲块列表**（free list），按内存 offset 排序。支持两个操作：

**分配（alloc）**：Best-Fit 策略
```
1. 遍历空闲块列表，找到"能装下所需大小"的最小块
2. 如果找到了 → 切一块出来，剩余部分留在空闲列表
3. 如果没找到 → 从 buffer 末尾分配新空间
```

**释放（free）**：归还 + 合并
```
1. 归还的内存块插入空闲列表（保持 offset 排序）
2. 检查是否和前一个空闲块相邻 → 合并
3. 检查是否和后一个空闲块相邻 → 合并
   ← 合并防止碎片化
```

**Galloc 统计信息**（每次执行完都会打印）：

```
┌─ Galloc 统计 ──────────────────────────┐
│ 总大小:        65536 bytes (64 KB)       │
│ 分配次数:          3                     │  ← wx, wx+b, out 各一次
│ ★ 复用次数:        1 (关键指标!)          │  ← out 复用了 wx 释放的空间！
│ 当前碎片:          1 个空闲块             │
└─────────────────────────────────────────┘
```

**复用次数 > 0 就说明 Galloc 在正常工作**——有空闲块被分配了，而不是每次都从 buffer 末尾分配新空间。

### 7.5 micro-ggml 的 Galloc 和真实 GGML 的对应

| 概念 | micro-ggml | 真实 GGML |
|------|-----------|----------|
| Compute Buffer | `mg_galloc->data` | `ggml_backend_buffer` |
| 分配器 | `mg_galloc_alloc()` (best-fit) | `ggml_dyn_tallocr_alloc()` (ggml-alloc.c:200) |
| 释放 | `mg_galloc_free()` (合并) | `ggml_dyn_tallocr_free()` |
| 引用计数 | `mg_tensor->use_count` | `cgraph->use_counts[]` (ggml-impl.h:336) |
| 生命周期分析 | `mg_graph_compute` 内联 | `ggml_gallocr_reserve_n()` (ggml-alloc.c:960) |

真实 GGML 的 Galloc 更复杂：
- 支持多个 backend（不同 GPU 各有自己的 compute buffer）
- 支持 tensor 的 data 可能在多个 buffer 之间迁移
- `use_counts` 通过 hash table 映射（需要 `ggml_hash_set`）

但**核心思想完全相同**：引用计数 + 空闲链表 = 中间结果内存的自动回收和复用。

---

## 第八章：全局视角 — 所有概念是怎么串起来的

### 8.1 一张图看懂 micro-ggml 的完整流程

```
                     ┌──────────────────┐
                     │  mg_init(size)   │  ← 创建内存池（大块连续内存）
                     │  一切从这里开始   │
                     └────────┬─────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼                               ▼
    ┌─────────────────────┐      ┌─────────────────────┐
    │ leaf_ctx             │      │ graph_ctx            │
    │ no_alloc = false     │      │ no_alloc = true      │
    │                      │      │                      │
    │ 在这里创建:           │      │ 在这里创建:           │
    │  w, x, b (叶子节点)   │      │  wx, wx_b, out (中间) │
    │  data 紧跟在结构体后  │      │  data = NULL         │
    │  立刻可写入           │      │  只贴标签(op+src)    │
    └──────────┬──────────┘      └──────────┬──────────┘
               │                            │
               │  创建叶子节点                │  构建计算图
               │  mg_new_tensor_2d()        │  mg_add(), mg_mul_mat()
               │                            │  mg_relu()
               │                            │
               │    ┌───────────────────────┘
               │    │  中间节点通过 src[] 指向叶子节点
               │    ▼
               │  ┌──────────────────────────┐
               │  │ out: op=RELU, src=[wx_b] │
               │  │ wx_b: op=ADD, src=[wx,b] │
               │  │ wx: op=MUL_MAT, src=[w,x]│
               │  │ w,x,b: op=NONE, src=[]  │
               │  └──────────┬───────────────┘
               │             │
               │    mg_build_forward(gf, out)
               │             │  ← DFS 拓扑排序
               │             ▼
               │    ┌──────────────────────┐
               │    │ gf->nodes =          │
               │    │ [w, x, wx, b, wx_b,  │
               │    │  out]                │
               │    └──────────┬───────────┘
               │               │
               │    mg_graph_compute(gf, galloc)
               │               │  ← 遍历数组，执行每个节点
               │               ▼
               │    ┌──────────────────────┐
               │    │ 节点 w:  skip        │
               │    │ 节点 x:  skip        │
               │    │ 节点 wx: 计算矩阵乘法 │ ← 读 w->data, x->data
               │    │ 节点 b:  skip        │    写 wx->data
               │    │ 节点 wx_b: 计算加法   │
               │    │ 节点 out: 计算 ReLU   │
               │    └──────────┬───────────┘
               │               │
               │               ▼
               │         out->data = [4.0, 3.0] ✓
               │
               │    ┌─── 图复用 ──────────────┐
               │    │ 修改 x->data 的内容      │
               │    │ 直接 mg_graph_compute() │ ← 不重建图！
               │    │ out 自动更新            │
               │    └─────────────────────────┘
               │
               ▼
         mg_free()  ← 整块内存池一起释放
```

### 8.2 核心概念之间的关系

```
mg_context (内存池，管理 tensor 结构体和权重数据)
  │
  ├── 在里面创建 mg_tensor (张量)
  │     │
  │     ├── 叶子节点: op=NONE, data≠NULL (权重/输入)
  │     │    └── data 和结构体都在 Arena 里，一起生一起死
  │     │
  │     └── 中间节点: op≠NONE, data=NULL (待计算)
  │           │    └── 只有结构体在 Arena 里，data 交给 Galloc
  │           │
  │           └── 通过 src[] 指针互相引用
  │                 │
  │                 └── 形成有向无环图 (DAG)
  │                       │
  │                 mg_build_forward()
  │                       │
  │                       ▼
  │                 mg_cgraph (拓扑排序后的数组)
  │                       │
  │ mg_galloc (compute buffer，管理中间结果数据)
  │  │                    │
  │  │ 大块内存 + 空闲链表  │
  │  │ 支持单独分配/释放    │
  │  │                    │
  │  └──────→ mg_graph_compute(gf, galloc)
  │                       │
  │                       ├── 统计 use_count
  │                       ├── galloc_alloc() 分配每个节点的输出
  │                       ├── 执行计算
  │                       ├── use_count-- → 归零: galloc_free()
  │                       │
  │                       ├── 第 1 次: 完整执行
  │                       ├── 第 2 次: galloc_reset + 复用图
  │                       └── ...
  │
  ├── mg_galloc_destroy(galloc)
  └── mg_free(ctx)  ← Arena 整块释放（结构体 + 权重数据）
```

### 8.3 真实 GGML 和 micro-ggml 的对应关系

| 概念 | micro-ggml | 真实 GGML 源码位置 |
|------|-----------|-------------------|
| 内存池 | `mg_context` + `mg_init()` | `ggml_context` + `ggml_init()` (`ggml.c:1557`) |
| 张量结构体 | `mg_tensor` | `ggml_tensor` (`ggml.h:660`) |
| 创建张量 | `mg_new_tensor_impl()` | `ggml_new_tensor_impl()` (`ggml.c:1712`) |
| 构建操作（不计算） | `mg_add()`, `mg_mul_mat()` | `ggml_add_impl()` (`ggml.c:2004`) 等 |
| 构建计算图 | `mg_build_forward()` | `ggml_build_forward_expand()` |
| 执行计算图 | `mg_graph_compute(gf, galloc)` | `ggml_graph_compute_thread()` (`ggml-cpu.c:2962`) |
| 操作分发 | `mg_graph_compute()` 里的 `switch` | `ggml_compute_forward()` (`ggml-cpu.c:1692`) |
| 图级内存分配 | `mg_galloc_alloc()` / `mg_galloc_free()` | `ggml_dyn_tallocr` / `ggml_gallocr` (`ggml-alloc.c:200,960`) |
| 引用计数回收 | `mg_tensor->use_count` | `cgraph->use_counts[]` (`ggml-impl.h:336`) |
| 具体计算 | `mg_compute_forward_add()` 等 | `ggml_compute_forward_add()` 等 |

---

## 第九章：从 micro-ggml 到真实 GGML 的差距

micro-ggml 只有 ~400 行，真实 GGML 有 ~8000 行 + 各后端。差距在哪？在同一个骨架上叠加的"生产级特性"：

| 特性 | micro-ggml | 真实 GGML 怎么做的 |
|------|-----------|-------------------|
| **量化** | 只有 F32 | 40+ 种量化格式（Q4_0, Q8_K, IQ2_XXS...），在同一个 `ggml_compute_forward()` 的 switch 里多了几十个 case，每个 case 内部用 SIMD 指令加速 |
| **多线程** | 单线程 | 每个操作的 `compute_forward` 函数里，按行把数据切分给多个线程并行处理。每个节点计算后用 barrier 同步 |
| **GPU 后端** | 只有 CPU | `ggml_backend` 抽象了 CPU/CUDA/Metal/Vulkan。`mg_graph_compute` 的 switch 不变，但 `node->data` 可能在 GPU 显存上 |
| **内存管理** | arena（权重）+ Galloc（中间结果，best-fit + use_count 回收） | `backend_buffer`（权重）+ `compute buffer`（由 scheduler 的 galloc 管理，支持多后端）+ `scratch buffer`（操作内部临时空间） |
| **图复用** | 手动改叶子数据 | 自动 `can_reuse()` 检查：确认 batch 大小、序列数、采样器等没变，自动决定是否重建图 |
| **视图系统** | 无 | 完整的 `view_src` + `view_offs` 链，reshape/transpose/permute 全部零拷贝 |

但无论添加了多少特性，**骨架没有变**：`mg_new_tensor_impl` 就是 `ggml_new_tensor_impl`，`mg_graph_compute` 就是 `ggml_graph_compute_thread`。

---

## 附录：建议的学习路径

1. **先看懂 `mg_new_tensor_impl` 的 5 个步骤**——这 50 行代码是整个系统的核心
2. **再追踪一次完整流程**——从 `mg_init` 到 `mg_graph_compute`，看输出是怎么一步步算出来的
3. **然后看 `test.c` 的三个测试**——理解"构建≠计算"和"图复用"
4. **最后打开真实 GGML 源码**——对照附表里的位置，看同一个概念在真实代码里是怎么扩展的

如果你卡在任何一步，去问 AI："micro-ggml 里 mg_new_tensor_impl 的第 X 步是什么意思？"——现在你有了一个足够小的代码库，任何问题都可以快速定位。
