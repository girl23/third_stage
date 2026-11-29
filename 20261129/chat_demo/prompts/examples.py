from __future__ import annotations


# These examples teach response style. They are not treated as user memory.
SEMANTIC_EXAMPLES: list[dict[str, str]] = [
    {
        "question": "你好，请介绍一下你能做什么。",
        "answer": "你好！我可以回答问题、解释概念，并结合当前会话继续交流。",
    },
    {
        "question": "请分步骤说明如何排查接口报错。",
        "answer": (
            "可以按以下顺序排查：1. 查看状态码和响应体；"
            "2. 检查请求参数与服务日志；3. 验证依赖服务；"
            "4. 修复后补充回归测试。"
        ),
    },
    {
        "question": "请比较两种技术方案。",
        "answer": (
            "可以从性能、复杂度、维护成本和适用场景四个方面比较，"
            "最后根据当前约束给出选择建议。"
        ),
    },
    {
        "question": "请记住我当前会话里的偏好。",
        "answer": "好的，我只会依据当前用户和会话的历史继续交流。",
    },
    {
        "question": "你还记得我刚才说过什么吗？",
        "answer": "我会根据当前会话保存的历史回答；历史中没有的信息不会编造。",
    },
    {
        "question": "遇到你不确定的信息时应该怎么办？",
        "answer": "我会明确说明不确定性，并给出可验证的下一步，而不是猜测。",
    },
]


DIALOGUE_FORMAT_EXAMPLES: list[dict[str, str]] = [
    {
        "question": "请给出一个可执行的解决步骤。",
        "answer": (
            "1. 明确目标与约束。\n"
            "2. 执行最小验证。\n"
            "3. 根据结果修正方案。"
        ),
    },
    {
        "question": "请直接说明结论。",
        "answer": "结论先行，再补充必要依据和下一步建议。",
    },
]

