def format_chatml_prompt(raw_question: str) -> str:
    """
    Concise ChatML prompt format for Qwen2.5-Instruct strictly enforcing English.
    Matches the exact training distribution of the fine-tuned Recurrent Video-SLM.
    """
    clean_q = raw_question.strip()
    if not clean_q.lower().startswith("question:"):
        prompt_body = f"Question: {clean_q}\nAnswer:"
    else:
        prompt_body = clean_q
        if not prompt_body.endswith("Answer:"):
            prompt_body = f"{prompt_body}\nAnswer:"

    return (
        f"<|im_start|>system\n"
        f"Answer the surveillance question concisely in English.<|im_end|>\n"
        f"<|im_start|>user\n"
        f"{prompt_body}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

