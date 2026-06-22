/**
 * micro-ggml — 一个 ~400 行的 GGML 简化实现
 *
 * 保留了 GGML 的核心设计：
 *   - 张量 = 身份证（形状/步长/操作/src[]/data）
 *   - 内存池（Arena Allocator）
 *   - 计算图 = DAG + 拓扑排序
 *   - 延迟执行（构建和计算分离）
 *   - 图复用（结构不变，只更新数据）
 *
 * 省略了：
 *   - 量化、多线程、GPU后端、视图系统、自动微分
 */

#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================
//  第 1 部分：数据类型
// ============================================================
enum mg_type {
    MG_TYPE_F32 = 0,  // 32位浮点（我们只实现这一种）
    MG_TYPE_COUNT,
};

static inline size_t mg_type_size(enum mg_type type) {
    switch (type) {
        case MG_TYPE_F32: return sizeof(float);
        default: return 0;
    }
}

// ============================================================
//  第 2 部分：操作类型
// ============================================================
enum mg_op {
    MG_OP_NONE = 0,    // 叶子节点（输入/权重），不需要计算
    MG_OP_ADD,         // 逐元素加法
    MG_OP_MUL,         // 逐元素乘法
    MG_OP_MUL_MAT,     // 矩阵乘法
    MG_OP_RELU,        // ReLU激活
    MG_OP_SOFTMAX,     // Softmax
    MG_OP_RESHAPE,     // 变形（零拷贝，只改ne/nb）
};

#define MG_MAX_DIMS 4
#define MG_MAX_SRC  4    // 一个操作最多有几个输入
#define MG_MAX_NAME 32

// ============================================================
//  第 3 部分：张量（核心数据结构！）
// ============================================================
//
// 这是 GGML 最重要的设计，每个张量都是计算图中的一个节点。
// 它同时扮演两个角色：
//   1. 数据容器（通过 data 指针）
//   2. 计算图中的节点（通过 op + src[] 记录"我是怎么算出来的"）
//
typedef struct mg_tensor {
    enum mg_type type;           // 数据类型

    int     ne[MG_MAX_DIMS];    // 各维度元素个数  ne[0]=列, ne[1]=行, ne[2]=批, ne[3]=..
    size_t  nb[MG_MAX_DIMS];    // 各维度步长(字节)  nb[0]=元素大小, nb[1]=行步长, ...

    enum mg_op op;              // 这个张量是哪个操作的结果（叶子节点为 MG_OP_NONE）
    int     op_params[4];       // 操作参数（如 reshape 的目标形状）

    struct mg_tensor * src[MG_MAX_SRC]; // 输入张量（NULL 表示叶子节点）

    void * data;                // 指向实际数据的指针（在内存池或 galloc 或 malloc 中）
    bool   data_owned;           // data 是否需要被 free（galloc 分配的标记）

    int    use_count;            // 被多少个下游节点引用（用于生命周期管理）

    char name[MG_MAX_NAME];     // 名字（调试用）
} mg_tensor;

// ============================================================
//  第 4 部分：内存池（Arena Allocator）
// ============================================================
//
// 所有张量（包括它们的 data）都从这里分配。
// 一块连续内存，分配就是移动尾指针，释放就是整块一起释放。
//
typedef struct mg_context {
    size_t mem_size;         // 总大小
    void * mem_buffer;       // 内存块
    size_t used;             // 已使用字节数
    int    n_objects;        // 分配了多少个对象
    bool   no_alloc;         // 如果为 true，创建张量时不分配数据空间
} mg_context;

// ============================================================
//  第 5 部分：计算图
// ============================================================
typedef struct mg_cgraph {
    int size;                 // 最大节点数
    int n_nodes;              // 当前节点数
    mg_tensor ** nodes;       // 拓扑排序后的节点数组
} mg_cgraph;

// ============================================================
//  第 6 部分：Galloc（图级内存分配器）
// ============================================================
//
//  管理 compute buffer：一个大块内存 + 空闲块链表。
//  支持分配(alloc)和释放(free)，按 best-fit 复用空闲空间。
//  通过 use_count 自动管理张量数据何时可以释放。
//
typedef struct mg_galloc {
    void * data;              // compute buffer（一大块连续内存）
    size_t size;              // 总大小

    // 空闲块链表：每个元素是 {offset, size}
    size_t * free_offsets;
    size_t * free_sizes;
    int      n_free_blocks;
    int      max_free_blocks;

    size_t high_water_mark;   // bump 分配的高水位线（已分配区域的最大偏移）

    // 统计（调试用）
    size_t alloc_count;       // 一共分配了多少次
    size_t alloc_bytes;       // 一共分配了多少字节
    size_t reuse_count;       // 复用空闲块的次数（关键指标！）
} mg_galloc;

// ============================================================
//  API 声明
// ============================================================

// --- 内存池 ---
mg_context * mg_init(size_t mem_size, bool no_alloc);
void         mg_free(mg_context * ctx);

// --- 创建张量 ---
mg_tensor * mg_new_tensor_1d(mg_context * ctx, enum mg_type type, int ne0);
mg_tensor * mg_new_tensor_2d(mg_context * ctx, enum mg_type type, int ne0, int ne1);
mg_tensor * mg_new_tensor_3d(mg_context * ctx, enum mg_type type, int ne0, int ne1, int ne2);

// --- 辅助函数 ---
int    mg_n_dims(const mg_tensor * t);
size_t mg_nbytes(const mg_tensor * t);
int    mg_nelements(const mg_tensor * t);
void   mg_set_f32_1d(mg_tensor * t, int i, float val);
float  mg_get_f32_1d(const mg_tensor * t, int i);
void   mg_set_name(mg_tensor * t, const char * name);

// --- 操作用来"构建计算图"（不计算！） ---
mg_tensor * mg_add      (mg_context * ctx, mg_tensor * a, mg_tensor * b);
mg_tensor * mg_mul      (mg_context * ctx, mg_tensor * a, mg_tensor * b);
mg_tensor * mg_mul_mat  (mg_context * ctx, mg_tensor * a, mg_tensor * b);
mg_tensor * mg_relu     (mg_context * ctx, mg_tensor * a);
mg_tensor * mg_softmax  (mg_context * ctx, mg_tensor * a);
mg_tensor * mg_reshape_2d(mg_context * ctx, mg_tensor * a, int ne0, int ne1);

// --- 计算图 ---
mg_cgraph * mg_new_graph(int max_nodes);
void        mg_free_graph(mg_cgraph * gf);
void        mg_build_forward(mg_cgraph * gf, mg_tensor * result);

// --- Galloc（图级内存分配器） ---
mg_galloc * mg_galloc_init(size_t total_size);
void        mg_galloc_free(mg_galloc * galloc, void * ptr, size_t size);
void *      mg_galloc_alloc(mg_galloc * galloc, size_t size);
void        mg_galloc_reset(mg_galloc * galloc);
void        mg_galloc_destroy(mg_galloc * galloc);
void        mg_galloc_print_stats(const mg_galloc * galloc);

// --- 执行计算图（真正计算！） ---
void mg_graph_compute(mg_cgraph * gf, mg_galloc * galloc);

// --- 性能 ---
size_t mg_used_mem(const mg_context * ctx);

#ifdef __cplusplus
}
#endif
