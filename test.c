/**
 * micro-ggml 测试程序
 *
 * 编译:
 *   cd learning_notes/micro-ggml
 *   gcc -o test test.c micro_ggml.c -lm
 *   ./test
 */

#include "micro_ggml.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// 打印张量的内容（方便调试）
void print_tensor(const char * label, mg_tensor * t) {
    printf("%s: shape=[", label);
    for (int i = 0; i < MG_MAX_DIMS; i++) {
        if (i > 0) printf(", ");
        printf("%d", t->ne[i]);
    }
    printf("], data=[");
    int nelem = mg_nelements(t);
    if (t->data) {
        for (int i = 0; i < nelem && i < 8; i++) {
            if (i > 0) printf(", ");
            printf("%.3f", mg_get_f32_1d(t, i));
        }
    } else {
        printf("NULL");
    }
    printf("]");
    if (nelem > 8) printf(" ...(%d more)", nelem - 8);
    printf("\n");
}

// 打印张量的内存布局
void print_memory_layout(mg_context * ctx) {
    printf("\n--- 内存池状态 ---\n");
    printf("总大小: %zu bytes\n", ctx->mem_size);
    printf("已使用: %zu bytes (%.1f%%)\n",
           ctx->used, 100.0 * ctx->used / ctx->mem_size);
    printf("对象数: %d\n", ctx->n_objects);

    // 遍历内存池里的所有张量（它们紧密排列）
    printf("物理布局:\n");
    void * base = ctx->mem_buffer;

    for (size_t pos = 0; pos < ctx->used; ) {
        mg_tensor * t = (mg_tensor *)((char *)base + pos);
        size_t tensor_size = sizeof(mg_tensor);  // 结构体大小

        // 数据大小
        bool has_data = (t->data == (void *)(t + 1));  // data 紧跟在结构体后面
        size_t data_size = has_data ? mg_nbytes(t) : 0;
        // 总大小（对齐后）
        size_t total = tensor_size + data_size;
        total = ((total + 15) / 16) * 16;  // MG_PAD 对齐

        printf("  [offset %4zu] ", pos);
        printf("%-20s ", t->name[0] ? t->name : "(unnamed)");
        printf("struct=%zuB, data=%zuB", tensor_size, data_size);
        if (t->op != MG_OP_NONE) {
            const char * op_names[] = {
                "?", "ADD", "MUL", "MUL_MAT", "RELU", "SOFTMAX", "RESHAPE"
            };
            printf(", op=%s", op_names[t->op]);
        } else {
            printf(", op=NONE(叶子)");
        }
        printf("\n");

        pos += total;
    }
}

// ============================================================
//  测试 1：最简单的计算图 — f(x) = relu(w*x + b)
// ============================================================
void test_neuron(void) {
    printf("\n");
    printf("╔══════════════════════════════════════════╗\n");
    printf("║  测试 1: f(x) = relu(w*x + b)            ║\n");
    printf("║  模拟一个神经元的计算                      ║\n");
    printf("╚══════════════════════════════════════════╝\n");

    // --- 第 1 步：创建内存池 ---
    // 注意: no_alloc=true 表示我们不为中间结果分配数据空间
    // 叶子节点（输入和权重）需要 no_alloc=false，这样 data 才不为 NULL
    mg_context * ctx = mg_init(1024 * 1024, true);  // 1 MB, no_alloc

    printf("\n第 1 步: 创建内存池 (1 MB, no_alloc=true)\n");
    print_memory_layout(ctx);

    // --- 第 2 步：创建叶子节点（输入数据和权重） ---
    // 叶子节点需要用 no_alloc=false 的 context，这样 data 才会有值
    mg_context * leaf_ctx = mg_init(1024 * 1024, false);

    // 输入 x [2, 1] = [3.0, 4.0]
    mg_tensor * x = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 2, 1);
    mg_set_name(x, "x");
    mg_set_f32_1d(x, 0, 3.0f);
    mg_set_f32_1d(x, 1, 4.0f);
    print_tensor("x", x);

    // 权重 w [2, 2] = [[1, 0], [0, 1]]
    // GGML 中 ne[0]=2, ne[1]=2 表示: 每行 2 个元素, 共 2 行
    // 即 K=2(公共维), M=2(行数)
    // w^T = w (单位矩阵的转置还是自己)
    mg_tensor * w = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 2, 2);
    mg_set_name(w, "w");
    mg_set_f32_1d(w, 0, 1.0f);  // w[0,0]
    mg_set_f32_1d(w, 1, 0.0f);  // w[0,1]
    mg_set_f32_1d(w, 2, 0.0f);  // w[1,0]
    mg_set_f32_1d(w, 3, 1.0f);  // w[1,1]
    print_tensor("w", w);

    // 偏置 b [2, 1] = [1.0, -1.0]
    // ne[0]=2, ne[1]=1 (1 行 2 个元素) — 和加法广播兼容
    mg_tensor * b = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 2, 1);
    mg_set_name(b, "b");
    mg_set_f32_1d(b, 0, 1.0f);
    mg_set_f32_1d(b, 1, -1.0f);
    print_tensor("b", b);

    // --- 第 3 步：构建计算图（不计算！） ---
    printf("\n第 2 步: 构建计算图（还没计算！）\n");

    mg_tensor * wx = mg_mul_mat(ctx, w, x);    // w·x: [2,1]
    mg_set_name(wx, "wx");
    printf("  创建节点: wx = w * x (形状 [%d, %d])\n", wx->ne[0], wx->ne[1]);

    mg_tensor * wx_plus_b = mg_add(ctx, wx, b); // w·x + b: [2,1]
    mg_set_name(wx_plus_b, "wx+b");
    printf("  创建节点: wx+b = wx + b (形状 [%d, %d])\n",
           wx_plus_b->ne[0], wx_plus_b->ne[1]);

    mg_tensor * result = mg_relu(ctx, wx_plus_b); // relu(w·x + b)
    mg_set_name(result, "relu(wx+b)");
    printf("  创建节点: result = relu(wx+b) (形状 [%d, %d])\n",
           result->ne[0], result->ne[1]);

    // 验证：所有计算节点的 data 都是 NULL
    printf("\n  验证: wx->data = %s\n", wx->data ? "NOT NULL (有值)" : "NULL (没算)");
    printf("  验证: result->data = %s\n", result->data ? "NOT NULL (有值)" : "NULL (没算)");

    print_memory_layout(ctx);

    // --- 第 4 步：构建计算图并执行 ---
    printf("\n第 3 步: 构建计算图并执行\n");

    mg_cgraph * gf = mg_new_graph(100);
    mg_build_forward(gf, result);
    printf("  计算图有 %d 个节点（拓扑排序后）\n", gf->n_nodes);
    printf("  节点顺序: ");
    for (int i = 0; i < gf->n_nodes; i++) {
        printf("%s%s", gf->nodes[i]->name,
               i < gf->n_nodes - 1 ? " → " : "");
    }
    printf("\n");

    mg_galloc * galloc = mg_galloc_init(64 * 1024);  // 64 KB compute buffer
    mg_graph_compute(gf, galloc);

    // --- 第 5 步：验证结果 ---
    printf("\n第 4 步: 验证结果\n");
    printf("  期望: relu([1,0;0,1] × [3,4] + [1,-1])\n");
    printf("      = relu([3,4] + [1,-1])\n");
    printf("      = relu([4,3])\n");
    printf("      = [4, 3]\n");
    printf("  实际: [%.1f, %.1f]\n",
           ((float*)result->data)[0], ((float*)result->data)[1]);

    // 统计 & 清理
    mg_galloc_print_stats(galloc);
    mg_galloc_destroy(galloc);
    mg_free_graph(gf);
    mg_free(leaf_ctx);
    mg_free(ctx);
}

// ============================================================
//  测试 2：验证"图复用"——两次执行同一张图
// ============================================================
void test_graph_reuse(void) {
    printf("\n");
    printf("╔══════════════════════════════════════════╗\n");
    printf("║  测试 2: 图复用                          ║\n");
    printf("║  构建一次图，更新输入数据，执行两次        ║\n");
    printf("╚══════════════════════════════════════════╝\n");

    mg_context * leaf_ctx = mg_init(1024 * 1024, false);
    mg_context * graph_ctx = mg_init(1024 * 1024, true);

    // 创建叶子节点
    mg_tensor * a = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 3, 1);
    mg_set_name(a, "a");
    mg_set_f32_1d(a, 0, 1.0f);
    mg_set_f32_1d(a, 1, 2.0f);
    mg_set_f32_1d(a, 2, 3.0f);

    mg_tensor * b = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 3, 1);
    mg_set_name(b, "b");
    mg_set_f32_1d(b, 0, 4.0f);
    mg_set_f32_1d(b, 1, 5.0f);
    mg_set_f32_1d(b, 2, 6.0f);

    // 构建图：result = a + b
    mg_tensor * result = mg_add(graph_ctx, a, b);
    mg_set_name(result, "a+b");

    // 第一次执行
    printf("\n第 1 次执行: a=[1,2,3], b=[4,5,6]\n");
    mg_cgraph * gf = mg_new_graph(100);
    mg_build_forward(gf, result);
    mg_galloc * galloc2 = mg_galloc_init(64 * 1024);
    mg_graph_compute(gf, galloc2);
    printf("结果: [%.0f, %.0f, %.0f]\n",
           ((float*)result->data)[0],
           ((float*)result->data)[1],
           ((float*)result->data)[2]);

    // 图复用：只更新叶子节点数据，不重建图！
    printf("\n第 2 次执行: 只更新 a 和 b 的数据，不重建图!\n");
    mg_set_f32_1d(a, 0, 100.0f);
    mg_set_f32_1d(a, 1, 200.0f);
    mg_set_f32_1d(a, 2, 300.0f);
    mg_set_f32_1d(b, 0, 10.0f);
    mg_set_f32_1d(b, 1, 20.0f);
    mg_set_f32_1d(b, 2, 30.0f);

    // 图复用：Galloc也需要重置（清空空闲列表，重新开始分配）
    mg_galloc_reset(galloc2);
    mg_graph_compute(gf, galloc2);
    printf("结果: [%.0f, %.0f, %.0f]\n",
           ((float*)result->data)[0],
           ((float*)result->data)[1],
           ((float*)result->data)[2]);

    mg_free_graph(gf);
    mg_galloc_destroy(galloc2);
    mg_free(graph_ctx);
    mg_free(leaf_ctx);
}

// ============================================================
//  测试 3：模拟简化的迷你神经网络
// ============================================================
void test_mini_network(void) {
    printf("\n");
    printf("╔══════════════════════════════════════════╗\n");
    printf("║  测试 3: 迷你神经网络                     ║\n");
    printf("║  input(3) → linear(3→2) → relu → output(2)║\n");
    printf("╚══════════════════════════════════════════╝\n");

    mg_context * leaf_ctx = mg_init(1024 * 1024, false);
    mg_context * graph_ctx = mg_init(1024 * 1024, true);

    // 输入层: 3 个特征，1 个样本
    mg_tensor * input = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 3, 1);
    mg_set_name(input, "input");
    mg_set_f32_1d(input, 0, 1.0f);  // 特征1
    mg_set_f32_1d(input, 1, 2.0f);  // 特征2
    mg_set_f32_1d(input, 2, 3.0f);  // 特征3

    // 权重 W: [3, 2] (3个输入, 2个输出)
    mg_tensor * W = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 3, 2);
    mg_set_name(W, "W");
    // W = [[1, 0.5], [0, 1], [-1, 0]]
    float w_vals[] = {1, 0, -1, 0.5, 1, 0};  // 列优先: w[i + j*K]
    for (int i = 0; i < 6; i++) mg_set_f32_1d(W, i, w_vals[i]);

    // 偏置 b: [2, 1]
    mg_tensor * bias = mg_new_tensor_2d(leaf_ctx, MG_TYPE_F32, 2, 1);
    mg_set_name(bias, "bias");
    mg_set_f32_1d(bias, 0, 0.1f);
    mg_set_f32_1d(bias, 1, -0.1f);

    // 构建网络: relu(W × input + bias)
    mg_tensor * linear = mg_mul_mat(graph_ctx, W, input);
    mg_set_name(linear, "linear");
    mg_tensor * biased = mg_add(graph_ctx, linear, bias);
    mg_set_name(biased, "biased");
    mg_tensor * output = mg_relu(graph_ctx, biased);
    mg_set_name(output, "output");

    // 打印图结构
    printf("\n图结构:\n");
    printf("  %s [%d,%d] × %s [%d,%d] → %s [%d,%d]\n",
           W->name, W->ne[0], W->ne[1],
           input->name, input->ne[0], input->ne[1],
           linear->name, linear->ne[0], linear->ne[1]);
    printf("  %s + %s → %s\n",
           linear->name, bias->name, biased->name);
    printf("  relu(%s) → %s\n", biased->name, output->name);

    // 执行
    mg_cgraph * gf = mg_new_graph(100);
    mg_build_forward(gf, output);
    mg_galloc * galloc = mg_galloc_init(64 * 1024);  // 64 KB compute buffer
    mg_graph_compute(gf, galloc);

    // 手动验证
    printf("\n手工验算:\n");
    printf("  W·input = [1*1+0*2+(-1)*3, 0.5*1+1*2+0*3]\n");
    printf("          = [-2, 2.5]\n");
    printf("  + bias  = [-2+0.1, 2.5+(-0.1)] = [-1.9, 2.4]\n");
    printf("  relu    = [max(0,-1.9), max(0,2.4)] = [0, 2.4]\n\n");
    printf("  输出: [%.1f, %.1f]\n",
           ((float*)output->data)[0], ((float*)output->data)[1]);

    mg_galloc_print_stats(galloc);
    mg_galloc_destroy(galloc);
    mg_free_graph(gf);
    mg_free(graph_ctx);
    mg_free(leaf_ctx);
}

int main(void) {
    printf("╔══════════════════════════════════════════╗\n");
    printf("║        micro-ggml 测试套件                ║\n");
    printf("║  理解 GGML 的 5 个核心概念:               ║\n");
    printf("║  1. 内存池 (Arena)                       ║\n");
    printf("║  2. 张量 = 身份证                        ║\n");
    printf("║  3. 构建图 ≠ 计算                        ║\n");
    printf("║  4. 拓扑排序 + 执行                       ║\n");
    printf("║  5. 图复用                               ║\n");
    printf("╚══════════════════════════════════════════╝\n");

    test_neuron();
    test_graph_reuse();
    test_mini_network();

    printf("\n所有测试完成!\n");
    return 0;
}
