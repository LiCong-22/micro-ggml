/**
 * micro-ggml 实现
 *
 * 阅读顺序（按重要性从高到低）：
 *   1. mg_init       — 理解 Arena Allocator
 *   2. mg_new_tensor  — 理解张量如何创建
 *   3. mg_add        — 理解"为什么构建图时不计算"
 *   4. mg_graph_compute — 理解"真正执行时发生了什么"
 *   5. mg_compute_forward_add — 理解一个具体操作的计算过程
 */

#include "micro_ggml.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// 辅助宏
#define MG_ASSERT(cond) if (!(cond)) { \
    fprintf(stderr, "MG_ASSERT(%s) failed at %s:%d\n", #cond, __FILE__, __LINE__); \
    abort(); \
}
#define MG_MAX(a, b) ((a) > (b) ? (a) : (b))
#define MG_MIN(a, b) ((a) < (b) ? (a) : (b))
#define MG_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))

static const size_t MG_MEM_ALIGN = 16;

// ============================================================
//  步骤 1：mg_init — Arena Allocator（内存池）
// ============================================================
//
//  类比：申请一块空地（malloc），以后所有张量都在上面"盖房子"。
//  不需要 free 单个张量——最后整块地一起回收。
//
//  GGML 对应：ggml_init()  (ggml.c:1557)
//
mg_context * mg_init(size_t mem_size, bool no_alloc) {
    mg_context * ctx = (mg_context *)malloc(sizeof(mg_context));

    // 对齐到 MG_MEM_ALIGN
    mem_size = MG_PAD(mem_size, MG_MEM_ALIGN);
    if (mem_size == 0) mem_size = MG_MEM_ALIGN;

    ctx->mem_size  = mem_size;
    ctx->mem_buffer = malloc(mem_size);
    ctx->used       = 0;
    ctx->n_objects  = 0;
    ctx->no_alloc   = no_alloc;

    return ctx;
}

void mg_free(mg_context * ctx) {
    if (ctx) {
        free(ctx->mem_buffer);
        free(ctx);
    }
}

size_t mg_used_mem(const mg_context * ctx) {
    return ctx->used;
}

// ============================================================
//  步骤 2：mg_new_tensor — 在内存池里创建张量
// ============================================================
//
//  这是 GGML 最核心的分配逻辑。做的事情：
//    1. 计算这个张量需要多少字节（结构体 + 数据）
//    2. 在内存池里切出这么多字节
//    3. 把 ggml_tensor 结构体放在切出来的空间开头
//    4. 把 data 指针设为紧跟在结构体后面的位置
//
//  GGML 对应：ggml_new_tensor_impl()  (ggml.c:1712)
//
static mg_tensor * mg_new_tensor_impl(
    mg_context * ctx,
    enum mg_type type,
    int n_dims,
    const int * ne)
{
    // --- 1. 计算数据大小 ---
    size_t data_size = mg_type_size(type);
    for (int i = 0; i < n_dims; i++) {
        data_size *= ne[i];
    }

    // --- 2. 决定是否为数据分配空间 ---
    size_t obj_size = sizeof(mg_tensor);  // 结构体固定大小
    if (!ctx->no_alloc) {
        obj_size += data_size;  // 数据紧跟在结构体后面
    }

    // --- 3. 在内存池中分配 ---
    //  对齐到 MG_MEM_ALIGN
    obj_size = MG_PAD(obj_size, MG_MEM_ALIGN);
    MG_ASSERT(ctx->used + obj_size <= ctx->mem_size);

    //  关键：从 mem_buffer + used 的位置切出 obj_size 字节
    mg_tensor * result = (mg_tensor *)((char *)ctx->mem_buffer + ctx->used);
    ctx->used += obj_size;
    ctx->n_objects++;

    // --- 4. 初始化结构体 ---
    memset(result, 0, sizeof(mg_tensor));
    result->type = type;

    // 设置 ne[]（未指定的维度默认为 1）
    for (int i = 0; i < MG_MAX_DIMS; i++) {
        result->ne[i] = (i < n_dims) ? ne[i] : 1;
    }

    // 设置 nb[]（步长）
    result->nb[0] = mg_type_size(type);                    // nb[0] = 元素大小
    result->nb[1] = result->nb[0] * result->ne[0];        // nb[1] = 一行的大小
    for (int i = 2; i < MG_MAX_DIMS; i++) {
        result->nb[i] = result->nb[i - 1] * result->ne[i - 1];
    }

    // --- 5. 设置 data 指针 ---
    if (ctx->no_alloc) {
        result->data = NULL;  // 先不分配，后面由 backend_buffer 接管
    } else {
        result->data = (void *)(result + 1);  // 紧跟在结构体后面！
    }

    result->op  = MG_OP_NONE;  // 叶子节点
    return result;
}

// 便捷函数
mg_tensor * mg_new_tensor_1d(mg_context * ctx, enum mg_type type, int ne0) {
    return mg_new_tensor_impl(ctx, type, 1, (int[]){ne0});
}
mg_tensor * mg_new_tensor_2d(mg_context * ctx, enum mg_type type, int ne0, int ne1) {
    return mg_new_tensor_impl(ctx, type, 2, (int[]){ne0, ne1});
}
mg_tensor * mg_new_tensor_3d(mg_context * ctx, enum mg_type type, int ne0, int ne1, int ne2) {
    return mg_new_tensor_impl(ctx, type, 3, (int[]){ne0, ne1, ne2});
}

// --- 辅助函数 ---
int mg_n_dims(const mg_tensor * t) {
    for (int i = MG_MAX_DIMS - 1; i >= 0; i--) {
        if (t->ne[i] > 1) return i + 1;
    }
    return 1;
}

size_t mg_nbytes(const mg_tensor * t) {
    size_t size = mg_type_size(t->type);
    int ndim = mg_n_dims(t);
    for (int i = 0; i < ndim; i++) {
        size *= t->ne[i];
    }
    return size;
}

int mg_nelements(const mg_tensor * t) {
    int n = 1;
    for (int i = 0; i < MG_MAX_DIMS; i++) n *= t->ne[i];
    return n;
}

void mg_set_f32_1d(mg_tensor * t, int i, float val) {
    MG_ASSERT(t->type == MG_TYPE_F32);
    MG_ASSERT(t->data != NULL);
    ((float *)t->data)[i] = val;
}

float mg_get_f32_1d(const mg_tensor * t, int i) {
    MG_ASSERT(t->type == MG_TYPE_F32);
    MG_ASSERT(t->data != NULL);
    return ((float *)t->data)[i];
}

void mg_set_name(mg_tensor * t, const char * name) {
    strncpy(t->name, name, MG_MAX_NAME - 1);
}

// ============================================================
//  步骤 3：mg_add — "构建计算图，但不计算"
// ============================================================
//
//  ★ 这是理解 GGML 的关键：mg_add 不执行加法！★
//
//  它只做一件事：在内存池里创建一个新张量 result，然后给 result
//  贴上标签："我是从 a 和 b 通过 ADD 运算得到的"。
//  真正的计算要等到 mg_graph_compute 才发生。
//
//  注意：这里用 no_alloc=true 创建 result，意味着 result->data=NULL，
//  因为中间结果的数据应该放在 compute buffer 里（第四节会讲）。
//
//  GGML 对应：ggml_add_impl()  (ggml.c:2004)
//
static mg_tensor * mg_binary_op(
    mg_context * ctx, mg_tensor * a, mg_tensor * b, enum mg_op op)
{
    // result 和 a 形状相同（逐元素操作）
    mg_tensor * result = mg_new_tensor_impl(ctx, a->type, mg_n_dims(a), a->ne);

    // 贴标签
    result->op     = op;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

mg_tensor * mg_add(mg_context * ctx, mg_tensor * a, mg_tensor * b) {
    return mg_binary_op(ctx, a, b, MG_OP_ADD);
}

mg_tensor * mg_mul(mg_context * ctx, mg_tensor * a, mg_tensor * b) {
    return mg_binary_op(ctx, a, b, MG_OP_MUL);
}

// ============================================================
//  矩阵乘法（构建，不计算）
// ============================================================
//
//  矩阵乘法 C = A × B
//  A: [K, M]（K列M行）
//  B: [K, N]（K列N行）
//  C: [N, M]（N列M行）
//
mg_tensor * mg_mul_mat(mg_context * ctx, mg_tensor * a, mg_tensor * b) {
    // C = A^T × B: A[K,M] → A^T[M,K] → C[M,N]
    // GGML 实际: result->ne[0] = a->ne[1], result->ne[1] = b->ne[1]
    int ne[2] = { (int)a->ne[1], (int)b->ne[1] };
    mg_tensor * result = mg_new_tensor_impl(ctx, a->type, 2, ne);
    result->op     = MG_OP_MUL_MAT;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}

// ============================================================
//  一元操作：ReLU, Softmax, Reshape
// ============================================================
mg_tensor * mg_relu(mg_context * ctx, mg_tensor * a) {
    mg_tensor * result = mg_new_tensor_impl(ctx, a->type, mg_n_dims(a), a->ne);
    result->op     = MG_OP_RELU;
    result->src[0] = a;
    return result;
}

mg_tensor * mg_softmax(mg_context * ctx, mg_tensor * a) {
    mg_tensor * result = mg_new_tensor_impl(ctx, a->type, mg_n_dims(a), a->ne);
    result->op     = MG_OP_SOFTMAX;
    result->src[0] = a;
    return result;
}

mg_tensor * mg_reshape_2d(mg_context * ctx, mg_tensor * a, int ne0, int ne1) {
    // Reshape 是"空操作"——不分配新数据，只改 ne 和 nb
    // 用 no_alloc 模式，数据复用 a 的
    int ne[2] = { ne0, ne1 };
    mg_tensor * result = mg_new_tensor_impl(ctx, a->type, 2, ne);
    result->op     = MG_OP_RESHAPE;
    result->src[0] = a;
    result->data   = a->data;  // ← 关键！指向同一块数据
    return result;
}

// ============================================================
//  步骤 4：计算图 — 拓扑排序 + 执行
// ============================================================

mg_cgraph * mg_new_graph(int max_nodes) {
    mg_cgraph * gf = (mg_cgraph *)malloc(sizeof(mg_cgraph));
    gf->size    = max_nodes;
    gf->n_nodes = 0;
    gf->nodes   = (mg_tensor **)calloc(max_nodes, sizeof(mg_tensor *));
    return gf;
}

void mg_free_graph(mg_cgraph * gf) {
    if (gf) {
        free(gf->nodes);
        free(gf);
    }
}

// 拓扑排序：从 result 出发，DFS 收集所有祖先节点
static void mg_visit(mg_tensor * node, mg_tensor ** visited, int * n_visited) {
    // 检查是否已经访问过
    for (int i = 0; i < *n_visited; i++) {
        if (visited[i] == node) return;
    }

    // 先递归访问所有 src（保证 src 在 node 之前）
    for (int i = 0; i < MG_MAX_SRC; i++) {
        if (node->src[i] != NULL) {
            mg_visit(node->src[i], visited, n_visited);
        }
    }

    // 把自己加入列表
    visited[*n_visited] = node;
    (*n_visited)++;
}

void mg_build_forward(mg_cgraph * gf, mg_tensor * result) {
    // 分配临时数组（假设最多 10000 个节点）
    mg_tensor ** visited = (mg_tensor **)calloc(10000, sizeof(mg_tensor *));
    int n_visited = 0;

    // DFS 收集所有需要计算的节点
    mg_visit(result, visited, &n_visited);

    // 结果就是拓扑排序后的顺序
    for (int i = 0; i < n_visited && i < gf->size; i++) {
        gf->nodes[i] = visited[i];
    }
    gf->n_nodes = n_visited;

    free(visited);
}

// ============================================================
//  步骤 5：mg_graph_compute — 真正执行！
// ============================================================
//
//  ★ 这是 GGML 的灵魂：遍历拓扑排序后的节点列表，对每个节点
//    执行其 op 对应的计算函数。
//
//  GGML 对应：ggml_graph_compute_thread()  (ggml-cpu.c:2962)
//             ggml_compute_forward()        (ggml-cpu.c:1692)
//
// ============================================================

// --- 具体操作的计算实现 ---

// 逐元素操作（add, mul, relu）— 线程安全版本
// 参数: nelem=总元素数, a/b=输入数据, result=输出数据
static void mg_compute_forward_add(
    const float * a, const float * b, float * result, int nelem)
{
    // TODO: 你来填！对每个元素做 a[i] + b[i]
    // 提示：一个 for 循环就够了
    for (int i = 0; i < nelem; i++) {
        result[i] = a[i] + b[i];
    }
}

static void mg_compute_forward_mul(
    const float * a, const float * b, float * result, int nelem)
{
    // TODO: 你来填！对每个元素做 a[i] * b[i]
    for (int i = 0; i < nelem; i++) {
        result[i] = a[i] * b[i];
    }
}

static void mg_compute_forward_relu(
    const float * a, float * result, int nelem)
{
    // TODO: 你来填！ReLU = max(0, a[i])
    for (int i = 0; i < nelem; i++) {
        result[i] = a[i] > 0 ? a[i] : 0;
    }
}

// 矩阵乘法 C = A × B
// A: [K, M]（即 ne[0]=K, ne[1]=M）
// B: [K, N]（即 ne[0]=K, ne[1]=N）
// C: [N, M]（即 ne[0]=N, ne[1]=M）
//
// 经典三重循环实现（为了学习清晰，不用 BLAS 优化）:
//   C[n][m] = sum_k A[k][m] * B[k][n]
//
//        K         N           N
//     ┌─────┐   ┌─────┐     ┌─────┐
//   M │  A  │ × │  B  │ = M │  C  │
//     └─────┘ K └─────┘     └─────┘
//
// TODO: 这是最重要的操作，你来填！
//
static void mg_compute_forward_mul_mat(
    const float * a, int K, int M,   // A^T: M行 K列
    const float * b, int N,          // B:   K行 N列
    float * result)                  // C:   M行 N列 (ne[0]=M, ne[1]=N)
{
    // 遍历 C 的每个元素 C[m][n]
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                // A[k][m] + B[k][n] → 在 ne/nb 布局中:
                //   a[k + m*K]: k 是列(m 行的第 k 个), m 是行号
                //   b[k + n*K]: k 是列(n 行的第 k 个), n 是行号
                sum += a[k + m * K] * b[k + n * K];
            }
            // C 的 ne[0]=M, ne[1]=N, 所以 C[m][n] = result[m + n*M]
            result[m + n * M] = sum;
        }
    }
}

// Softmax: result[i] = exp(a[i]) / sum_j(exp(a[j]))
static void mg_compute_forward_softmax(
    const float * a, float * result, int nelem)
{
    // 数值稳定性技巧：先减去最大值，防止 exp 溢出
    float max_val = a[0];
    for (int i = 1; i < nelem; i++) {
        if (a[i] > max_val) max_val = a[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < nelem; i++) {
        result[i] = expf(a[i] - max_val);
        sum += result[i];
    }
    for (int i = 0; i < nelem; i++) {
        result[i] /= sum;
    }
}

// ============================================================
//  Galloc：图级内存分配器
// ============================================================
//
//  每个节点的输出内存不再用 malloc，而是从 Galloc 管理的大块 buffer
//  中分配。节点用完后通过 use_count 引用计数自动回收，后续节点复用。
//
//  GGML 对应: ggml_dyn_tallocr  (ggml-alloc.c:200-260)
//             ggml_gallocr      (ggml-alloc.c:960-993)
//
// ============================================================

mg_galloc * mg_galloc_init(size_t total_size) {
    mg_galloc * g = (mg_galloc *)calloc(1, sizeof(mg_galloc));
    g->data = malloc(total_size);
    g->size = total_size;

    // 初始化空闲块数组（预留一些容量）
    g->max_free_blocks = 256;
    g->free_offsets = (size_t *)malloc(sizeof(size_t) * g->max_free_blocks);
    g->free_sizes  = (size_t *)malloc(sizeof(size_t) * g->max_free_blocks);
    g->n_free_blocks = 0;

    return g;
}

void mg_galloc_destroy(mg_galloc * g) {
    if (g) {
        free(g->data);
        free(g->free_offsets);
        free(g->free_sizes);
        free(g);
    }
}

void mg_galloc_reset(mg_galloc * g) {
    // 重置：清空空闲块列表（整个 buffer 重新变成一整块空闲空间）
    g->n_free_blocks = 0;
    g->alloc_count   = 0;
    g->alloc_bytes   = 0;
    g->reuse_count   = 0;
}

// ===== 分配：best-fit 策略 =====
void * mg_galloc_alloc(mg_galloc * g, size_t size) {
    // 对齐到 16 字节
    size = (size + 15) & ~15;

    g->alloc_count++;
    g->alloc_bytes += size;

    // --- 第 1 步：在现有空闲块中寻找 best-fit ---
    int    best_idx = -1;
    size_t best_fit = (size_t)-1;

    for (int i = 0; i < g->n_free_blocks; i++) {
        // 找能装下 size 的最小空闲块（减少碎片）
        if (g->free_sizes[i] >= size && g->free_sizes[i] < best_fit) {
            best_idx = i;
            best_fit = g->free_sizes[i];
        }
    }

    if (best_idx >= 0) {
        // ★ 找到了！从空闲块中切一块出来
        g->reuse_count++;
        void * ptr = (char *)g->data + g->free_offsets[best_idx];

        if (g->free_sizes[best_idx] == size) {
            // 完美匹配 → 删除这个空闲块
            for (int j = best_idx; j < g->n_free_blocks - 1; j++) {
                g->free_offsets[j] = g->free_offsets[j + 1];
                g->free_sizes[j]  = g->free_sizes[j + 1];
            }
            g->n_free_blocks--;
        } else {
            // 剩余部分变小 → 调整偏移和大小
            g->free_offsets[best_idx] += size;
            g->free_sizes[best_idx]  -= size;
        }
        return ptr;
    }

    // --- 第 2 步：没有合适的空闲块，从 buffer 末尾分配新区域 ---
    // 简单实现：用一个内部变量跟踪已用末尾（类似 Arena，但支持回收）
    // 计算方法: 遍历所有空闲块和已分配区域，找最大 offset
    size_t max_used = 0;
    for (int i = 0; i < g->n_free_blocks; i++) {
        size_t end = g->free_offsets[i] + g->free_sizes[i];
        if (end > max_used) max_used = end;
    }

    if (max_used + size > g->size) {
        fprintf(stderr, "Galloc: out of memory! need=%zu, available=%zu\n",
                size, g->size - max_used);
        return NULL;
    }

    void * ptr = (char *)g->data + max_used;
    return ptr;
}

// ===== 释放：归还到空闲列表，合并相邻块 =====
void mg_galloc_free(mg_galloc * g, void * ptr, size_t size) {
    if (!ptr || size == 0) return;

    size = (size + 15) & ~15;
    size_t offset = (char *)ptr - (char *)g->data;

    // --- 第 1 步：找到插入位置（按 offset 排序） ---
    int insert_pos = 0;
    while (insert_pos < g->n_free_blocks &&
           g->free_offsets[insert_pos] < offset) {
        insert_pos++;
    }

    // --- 第 2 步：检查是否可以和前一个块合并 ---
    if (insert_pos > 0) {
        size_t prev_end = g->free_offsets[insert_pos - 1] +
                          g->free_sizes[insert_pos - 1];
        if (prev_end == offset) {
            // 和后一个块相邻，合并
            g->free_sizes[insert_pos - 1] += size;
            // 再检查是否和后一个块也相邻
            if (insert_pos < g->n_free_blocks &&
                offset + size == g->free_offsets[insert_pos]) {
                g->free_sizes[insert_pos - 1] += g->free_sizes[insert_pos];
                // 删除被合并的块
                for (int j = insert_pos; j < g->n_free_blocks - 1; j++) {
                    g->free_offsets[j] = g->free_offsets[j + 1];
                    g->free_sizes[j]  = g->free_sizes[j + 1];
                }
                g->n_free_blocks--;
            }
            return;
        }
    }

    // --- 第 3 步：检查是否可以和后一个块合并 ---
    if (insert_pos < g->n_free_blocks &&
        offset + size == g->free_offsets[insert_pos]) {
        g->free_offsets[insert_pos] = offset;
        g->free_sizes[insert_pos]  += size;
        return;
    }

    // --- 第 4 步：不能合并，插入新的空闲块 ---
    if (g->n_free_blocks >= g->max_free_blocks) {
        g->max_free_blocks *= 2;
        g->free_offsets = realloc(g->free_offsets,
                                  sizeof(size_t) * g->max_free_blocks);
        g->free_sizes  = realloc(g->free_sizes,
                                  sizeof(size_t) * g->max_free_blocks);
    }

    for (int j = g->n_free_blocks; j > insert_pos; j--) {
        g->free_offsets[j] = g->free_offsets[j - 1];
        g->free_sizes[j]  = g->free_sizes[j - 1];
    }
    g->free_offsets[insert_pos] = offset;
    g->free_sizes[insert_pos]  = size;
    g->n_free_blocks++;
}

void mg_galloc_print_stats(const mg_galloc * g) {
    printf("\n  ┌─ Galloc 统计 ──────────────────────────┐\n");
    printf("  │ 总大小:     %8zu bytes (%zu KB)        \n",
           g->size, g->size / 1024);
    printf("  │ 分配次数:   %8zu                       \n", g->alloc_count);
    printf("  │ 分配字节:   %8zu                       \n", g->alloc_bytes);
    printf("  │ ★ 复用次数: %8zu (关键指标!)            \n", g->reuse_count);
    printf("  │ 当前碎片:   %8d 个空闲块               \n", g->n_free_blocks);

    size_t total_free = 0;
    for (int i = 0; i < g->n_free_blocks; i++) {
        total_free += g->free_sizes[i];
        printf("  │   空闲块[%d]: offset=%6zu, size=%6zu\n",
               i, g->free_offsets[i], g->free_sizes[i]);
    }
    printf("  │ 当前空闲:   %8zu bytes\n", total_free);
    printf("  └─────────────────────────────────────────┘\n\n");
}

// ============================================================
//  核心：遍历图的所有节点，按 op 类型分发执行
//  ★ 改造：用 Galloc 替代 malloc，支持 use_count 自动回收
// ============================================================
//
//  GGML 对应: ggml_graph_compute_thread()  (ggml-cpu.c:2962)
//             ggml_compute_forward()        (ggml-cpu.c:1692)
//             ggml_gallocr_reserve_n()      (ggml-alloc.c:960)
//
void mg_graph_compute(mg_cgraph * gf, mg_galloc * galloc) {
    printf("\n=== 开始执行计算图 (共 %d 个节点) ===\n", gf->n_nodes);

    // --- 第 0 步：计算每个张量的 use_count ---
    // 遍历所有节点，对每个节点的 src[]，把 src 的 use_count 加 1
    // 含义：use_count = "还有多少个下游节点需要读我的数据"
    for (int i = 0; i < gf->n_nodes; i++) {
        mg_tensor * node = gf->nodes[i];
        node->use_count = 0;  // 先清零
    }
    for (int i = 0; i < gf->n_nodes; i++) {
        mg_tensor * node = gf->nodes[i];
        for (int s = 0; s < MG_MAX_SRC; s++) {
            if (node->src[s] != NULL) {
                node->src[s]->use_count++;  // src 多了一个消费者
            }
        }
    }

    printf("  use_count 统计:\n");
    for (int i = 0; i < gf->n_nodes; i++) {
        mg_tensor * node = gf->nodes[i];
        printf("    %-20s use_count=%d  op=%d\n",
               node->name, node->use_count, node->op);
    }

    // --- 第 1 步：遍历执行 ---
    for (int i = 0; i < gf->n_nodes; i++) {
        mg_tensor * node = gf->nodes[i];

        // 跳过的节点（叶子、reshape）
        if (node->op == MG_OP_NONE || node->op == MG_OP_RESHAPE) {
            printf("  节点%3d: [%-12s] %-20s → 跳过 (use_count=%d)\n",
                   i, "", node->name, node->use_count);
            continue;
        }

        int nelem = mg_nelements(node);

        // ★ 改用 Galloc 分配（替代之前的 malloc）
        if (node->data == NULL) {
            size_t nbytes = mg_nbytes(node);
            node->data = mg_galloc_alloc(galloc, nbytes);
            node->data_owned = true;
            if (!node->data) {
                fprintf(stderr, "Galloc 分配失败: %s 需要 %zu 字节\n",
                        node->name, nbytes);
                MG_ASSERT(0);
            }
        }

        // --- 按 op 分发（和之前一样） ---
        switch (node->op) {
            case MG_OP_ADD:
                printf("  节点%3d: [ADD       ] %-20s (%d 元素)\n",
                       i, node->name, nelem);
                mg_compute_forward_add(
                    (float *)node->src[0]->data,
                    (float *)node->src[1]->data,
                    (float *)node->data, nelem);
                break;
            case MG_OP_MUL:
                printf("  节点%3d: [MUL       ] %-20s (%d 元素)\n",
                       i, node->name, nelem);
                mg_compute_forward_mul(
                    (float *)node->src[0]->data,
                    (float *)node->src[1]->data,
                    (float *)node->data, nelem);
                break;
            case MG_OP_MUL_MAT:
                printf("  节点%3d: [MUL_MAT   ] %-20s (A:%dx%d × B:%dx%d)\n",
                       i, node->name,
                       (int)node->src[0]->ne[0], (int)node->src[0]->ne[1],
                       (int)node->src[1]->ne[0], (int)node->src[1]->ne[1]);
                mg_compute_forward_mul_mat(
                    (float *)node->src[0]->data, node->src[0]->ne[0],
                    node->src[0]->ne[1],
                    (float *)node->src[1]->data, node->src[1]->ne[0],
                    (float *)node->data);
                break;
            case MG_OP_RELU:
                printf("  节点%3d: [RELU      ] %-20s (%d 元素)\n",
                       i, node->name, nelem);
                mg_compute_forward_relu(
                    (float *)node->src[0]->data,
                    (float *)node->data, nelem);
                break;
            case MG_OP_SOFTMAX:
                printf("  节点%3d: [SOFTMAX   ] %-20s (%d 元素)\n",
                       i, node->name, nelem);
                mg_compute_forward_softmax(
                    (float *)node->src[0]->data,
                    (float *)node->data, nelem);
                break;
            default: break;
        }

        // ★ 打印结果
        if (node->data) {
            printf("            → [");
            for (int j = 0; j < MG_MIN(5, nelem); j++) {
                printf("%.2f%s", ((float*)node->data)[j],
                       j < MG_MIN(5, nelem)-1 ? ", " : "");
            }
            if (nelem > 5) printf(", ...");
            printf("]\n");
        }

        // ★★★ 引用计数回收：节点算完后，它的输入可能不再需要了 ★★★
        for (int s = 0; s < MG_MAX_SRC; s++) {
            mg_tensor * src = node->src[s];
            if (src == NULL) continue;

            src->use_count--;  // 减少引用计数

            if (src->use_count == 0 && src->data_owned && src->data != NULL) {
                // 引用计数归零 → 没有下游节点需要它了 → 释放！
                printf("            ♻  释放 %s (use_count=0, 归还 %zu 字节)\n",
                       src->name, mg_nbytes(src));
                mg_galloc_free(galloc, src->data, mg_nbytes(src));
                src->data = NULL;
            }
        }
    }

    printf("=== 计算图执行完毕 ===\n");
}
