# Chinese Dialect Generation Details (Track 2)

Implementation settings for the 19 Chinese dialects in PolySpeech-100 (Sections 3.2.2–3.3 and Appendix A.5 of [the paper](https://arxiv.org/abs/2606.01016)). For Standard and CoT evaluation prompts, see Appendix B.3 and [`inference_qwen2_5_omni.py`](../inference_qwen2_5_omni.py).

## 1. Lexical Adaptation (Stage 1)

- **Model** — `Qwen/Qwen3-4B-Instruct-2507`
- **Decoding** — `max_new_tokens=2048`, `temperature=0.7`, `top_p=0.9`
- **Few-shot examples** — 32 Mandarin-to-dialect pairs across 19 dialects in [`dialect_prompts.json`](dialect_prompts.json)

We rewrite the passage, question, and four options together in one `user` message with no separate `system` prompt. In `{options_text}`, each option occupies one line, from `选项1: ...` to `选项4: ...`.

```text
你是一个精通中国各地方言的语言专家。请将以下的标准普通话文本（包括文章段落、问题和四个选项）改写为地道的【{dialect_cn}话】（{dialect_cn} dialect）。
{examples_str}
要求：
1. 保持原意不变，但必须使用该方言特有的词汇、句式和语气助词。
2. 保持回答选项的正确性逻辑。
3. 输出格式必须严格遵循JSON格式，包含 keys: "refined_passage", "refined_question", "refined_options"。
4. "refined_options" 应该是一个包含4个改写后选项字符串的列表。

待处理文本：
【文章】：{passage}
【问题】：{question}
【选项】：
{options_text}

请直接输出JSON结果，不要包含其他分析或Markdown标记。
```

## 2. Speech Synthesis (Stage 2)

- **Model** — `Fun-CosyVoice3-0.5B` (`inference_instruct2`, `stream=False`)
- **Reference audio** — Randomly sampled per utterance from CosyVoice examples and Mandarin corpus recordings

We follow the [CosyVoice 3.0 instruction format](https://github.com/QwenAudio/CosyVoice/blob/c93d3dda01ae69fde8a4b2372f0e4260135599c3/example.py#L85-L88) and synthesize each sentence of `refined_passage`, the `refined_question`, and each of the four `refined_options` separately.

```python
prompt = f"You are a helpful assistant. 请用{dialect_prompt}话表达。<|endofprompt|>"
output_gen = model.inference_instruct2(text, prompt, ref_audio_path, stream=False)
```

[`dialect_prompts.json`](dialect_prompts.json) provides the rewrite templates and TTS instructions for all 19 dialects. Section 3.3 describes the audio quality checks. Compare paired samples in the [interactive demo](https://youngseng.github.io/PolySpeech-100/).
