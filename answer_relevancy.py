#!/usr/bin/python3
# coding:utf-8
# author:yyq
# datetime:2026/3/16 17:44
# software: PyCharm
# Explanation:
from __future__ import annotations

import asyncio
import logging
import typing as t
from dataclasses import dataclass, field
logger = logging.getLogger(__name__)
import numpy as np

from ragas.metrics.base import (
    MetricOutputType,
    MetricType,
    MetricWithEmbeddings,
    MetricWithLLM,
    SingleTurnMetric,
)
from ragas.prompt import PydanticPrompt
from ragas.dataset_schema import SingleTurnSample
from pydantic import BaseModel


class ResponseRelevanceOutput(BaseModel):
    question: str
    noncommittal: int

class ResponseRelevanceInput(BaseModel):
    response: str


class CustomVehicleResponseRelevancePrompt(
    PydanticPrompt[ResponseRelevanceInput, ResponseRelevanceOutput]
):
    instruction = """
    任务说明：
    1. 根据提供的答案，反向生成合理的问题
    2. 评估答案的明确性：
       - 明确答案：包含具体信息、数据或操作步骤
       - 模棱两可答案：包含"可能"、"大概"、"不确定"、"建议咨询"等模糊表述
       
    判断标准：
    - 输出 0：答案明确（如"轮胎胎压为230 kPa"）
    - 输出 1：答案模棱两可（如"轮胎胎压大概在2.0-2.5之间"）
    
    输出要求：
    - 必须使用中文
    - 生成的问题必须是自然、符合中文表达习惯的问题
    - 不要添加任何解释，只输出 JSON 格式的结果
    """
    input_model = ResponseRelevanceInput
    output_model = ResponseRelevanceOutput
    examples = [
        (
            ResponseRelevanceInput(
                response="""阿尔伯特·爱因斯坦出生在德国.""",
            ),
            ResponseRelevanceOutput(
                question="阿尔伯特·爱因斯坦出生在哪里？",
                noncommittal=0,
            ),
        ),
        (
            ResponseRelevanceInput(
                response=""" 我不了解 2023 年发明的智能手机的突破性功能，因为我不知道 2022 年以后的信息。""",
            ),
            ResponseRelevanceOutput(
                question="2023年发明的智能手机的突破性功能是什么？",
                noncommittal=1,
            ),
        ),
    ]

# 3. 替换自定义 Prompt 到 AnswerRelevancy 类
@dataclass
class CustomAnswerRelevancy(MetricWithLLM, MetricWithEmbeddings, SingleTurnMetric):
    name: str = "answer_relevancy"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {
            MetricType.SINGLE_TURN: {"user_input", "response"},
        }
    )
    output_type = MetricOutputType.CONTINUOUS

    # 核心：使用自定义的 Prompt
    question_generation: PydanticPrompt = CustomVehicleResponseRelevancePrompt()
    strictness: int = 3  # 可调整生成问题的数量

    # 复用原有计算逻辑（无需改）
    def calculate_similarity(self, question: str, generated_questions: list[str]):
        assert self.embeddings is not None, f"Error: '{self.name}' requires embeddings to be set."
        question_vec = np.asarray(self.embeddings.embed_query(question)).reshape(1, -1)
        gen_question_vec = np.asarray(
            self.embeddings.embed_documents(generated_questions)
        ).reshape(len(generated_questions), -1)
        norm = np.linalg.norm(gen_question_vec, axis=1) * np.linalg.norm(
            question_vec, axis=1
        )
        return (
            np.dot(gen_question_vec, question_vec.T).reshape(
                -1,
            )
            / norm
        )

    def _calculate_score(
        self, answers: t.Sequence[ResponseRelevanceOutput], row: t.Dict
    ) -> float:
        question = row["user_input"]
        gen_questions = [answer.question for answer in answers]
        committal = np.any([answer.noncommittal for answer in answers])
        if all(q == "" for q in gen_questions):
            logger.warning(
                "Invalid JSON response. Expected dictionary with key 'question'"
            )
            score = np.nan
        else:
            cosine_sim = self.calculate_similarity(question, gen_questions)
            score = cosine_sim.mean() * int(not committal)

        return score

    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: t.Any
    ) -> float:
        row = sample.to_dict()
        return await self._ascore(row, callbacks)

    async def _ascore(self, row: t.Dict, callbacks: t.Any) -> float:
        assert self.llm is not None, "LLM is not set"

        prompt_input = ResponseRelevanceInput(response=row["response"])
        tasks = [
            self.question_generation.generate(
                data=prompt_input,
                llm=self.llm,
                callbacks=callbacks,
            )
            for _ in range(self.strictness)
        ]
        responses = await asyncio.gather(*tasks)

        return self._calculate_score(responses, row)

# 4. 实例化自定义指标（供评测使用）
answer_relevancy = CustomAnswerRelevancy()