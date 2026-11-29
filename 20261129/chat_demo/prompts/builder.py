from __future__ import annotations

# 结果用不可变 dataclass 承载，避免调用方误改
from dataclasses import dataclass
# Protocol：定义选择器鸭子类型；Sequence：只读历史序列
from typing import Protocol, Sequence

# 最终可 invoke/ainvoke 的提示词值类型
from langchain_core.prompt_values import ChatPromptValue
# 各类提示词模板组件
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    FewShotPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)

# 固定对话格式示例（非语义检索）
from day2.chat_demo.prompts.examples import DIALOGUE_FORMAT_EXAMPLES
# 历史消息结构
from day2.chat_demo.repositories.memory import MemoryMessage


# 系统侧硬约束：多用户隔离、不编造记忆、示例仅学风格
SYSTEM_PROMPT = """你是一个严谨、友好的中文 AI 助手。
请遵守以下规则：
1. 优先使用当前 user_id 和 session_id 对应的会话历史，保持上下文连续。
2. 不得推断、泄露或混用其他用户和其他会话的信息。
3. 如果当前历史中没有相关信息，请明确说明，不要编造记忆。
4. 示例只用于学习回答风格，不得当作当前用户的真实经历。
5. 回答应直接、准确；复杂问题使用清晰的步骤或列表。"""


class ExampleSelector(Protocol):
    """示例选择器协议：只要实现 select_examples 即可注入，便于测试替身。"""

    def select_examples(
        self,
        # 通常传入 {"question": 用户问题}
        input_variables: dict[str, str],
    ) -> list[dict[str, str]]: ...


@dataclass(frozen=True, slots=True)
class PromptBuildResult:
    """一次构建的产物：可送模型的 prompt + 本轮选用的示例（供 API 回显）。"""

    # LangChain 提示词值，后续交给 model.ainvoke
    prompt: ChatPromptValue
    # 元组防止调用方原地修改示例列表
    used_examples: tuple[dict[str, str], ...]


class ChatPromptBuilder:
    """只负责组 prompt，不感知记忆如何存储、模型如何部署。"""

    def __init__(self, example_selector: ExampleSelector) -> None:
        # 保存选择器引用；生产为语义选择器，测试可为 FakeExampleSelector
        self._example_selector = example_selector

    def build(
        self,
        # 当前用户问题
        question: str,
        # 已按时间正序的会话历史
        history: Sequence[MemoryMessage],
    ) -> PromptBuildResult:
        """按「系统规则 → 语义示例文本 → 格式示例 → 历史 → 当前问题」拼装提示词。"""
        # 根据问题语义挑选风格示例
        selected_examples = self._example_selector.select_examples(
            {"question": question}
        )
        # 深拷贝为独立 dict 元组，切断与选择器内部结构的引用
        used_examples = tuple(dict(example) for example in selected_examples)

        # 把选中示例格式化成一段纯文本，放进第二条 system 消息
        reference_prompt = FewShotPromptTemplate(
            # 本轮选中的示例
            examples=selected_examples,
            # 单条示例的展示模板
            example_prompt=PromptTemplate.from_template(
                "用户：{question}\n助手：{answer}"
            ),
            # 前缀说明用途，降低模型把示例当真实记忆的风险
            prefix="语义相似参考示例（仅学习表达方式）：\n",
            # 无额外后缀；当前问题在后面 human 消息里给出
            suffix="",
            # 该模板 format 时不再需要外部变量
            input_variables=[],
        )
        # 渲染为字符串，供 ChatPromptTemplate 的 reference_examples 占位符使用
        reference_text = reference_prompt.format()

        # 以消息对形式嵌入固定格式示例，强化「问答」节奏
        dialogue_examples = FewShotChatMessagePromptTemplate(
            # 静态格式示例集
            examples=DIALOGUE_FORMAT_EXAMPLES,
            # 每条示例展开为 human + ai 两条消息
            example_prompt=ChatPromptTemplate.from_messages(
                [
                    ("human", "{question}"),
                    ("ai", "{answer}"),
                ]
            ),
        )

        # 最终聊天模板：系统规则、示例说明、格式示例、历史占位、当前问题
        chat_prompt = ChatPromptTemplate.from_messages(
            [
                # 全局行为约束
                ("system", SYSTEM_PROMPT),
                # 注入语义示例纯文本，再次强调「不是用户记忆」
                (
                    "system",
                    "以下是语义相似示例，只参考回答风格，不是用户记忆：\n"
                    "{reference_examples}",
                ),
                # 插入对话格式 few-shot 消息
                dialogue_examples,
                # 运行时填入真实会话历史
                MessagesPlaceholder(variable_name="history"),
                # 当前用户问题放在最后，符合常见对话习惯
                ("human", "{question}"),
            ]
        )

        # 填充变量，得到可直接送给模型的 PromptValue
        prompt_value = chat_prompt.invoke(
            {
                # 语义示例文本
                "reference_examples": reference_text,
                # 历史角色映射到 LangChain 的 human/ai
                "history": [
                    (
                        "human" if message.role == "user" else "ai",
                        message.content,
                    )
                    for message in history
                ],
                # 当前问题
                "question": question,
            }
        )
        # 返回 prompt 与示例元数据
        return PromptBuildResult(
            prompt=prompt_value,
            used_examples=used_examples,
        )
