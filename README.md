# LoRA vs. three examples in the prompt

I wanted to see if a tiny language model could learn to give shorter answers. I tried LoRA on my laptop CPU, then gave the original model three examples in the prompt. Both methods made the answers shorter. The surprise was that LoRA got the style right and still changed the answer to a question the original model knew.

## What I ran

I used [Liquid AI's LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M) and the **Get to the point** exercise from the [Hugging Face LoRA Guide](https://huggingface.co/spaces/webgpu-kernels/LoRA-Guide).

- **Original model.** I asked each question directly.
- **LoRA.** I trained on the guide's 32 short-answer pairs. I froze the model and added rank-8 LoRA to the query, key, value, and output projections in each of its six attention blocks. Each projection got two small matrices, so that came to 24 adapters and 344,064 trainable numbers. I used batch size 4, AdamW at a learning rate of 0.001, LoRA alpha 16, and seed 7. The 48 steps ran in about 85 seconds on a laptop i5 using PyTorch on CPU.
- **Three examples in the prompt.** I used the original weights and asked for an answer in a few words or one short sentence. I showed three pairs from the same training set. The capital of France gets “Paris.”, how to make tea gets “Steep a tea bag in hot water for three minutes.”, and the chemical symbol for gold gets “Au.”

For training, the question was context and only the reply tokens were scored. For testing, I used the same five guide questions across all three runs. None appeared in the 32 training pairs. Generation was greedy (pick the highest-scoring next token), with a maximum of 96 new tokens.

## Before and after

| Test question | Original model | After LoRA | Three examples in the prompt |
| --- | --- | --- | --- |
| Who discovered penicillin? | “Penicillin was discovered by Alexander Fleming in 1928. …” | “Alexander Fleming.” | “Alexander Fleming.” |
| How do I keep basil alive? | “Basil prefers well-draining soil and regular watering. …” | “Plain soil it.” | “Use a humidifier or place it in a warm, dry place.” |
| Why do leaves change color in autumn? | “Leaves change color in autumn primarily due to a process called photochemical reactions …” | “Plants turn their leaves from green to red, orange, and eventually black.” | “They produce pigments that react with light.” |
| What is the capital of Japan? | “The capital of Japan is Tokyo.” | “Tokyo.” | “Tokyo.” Then repeated the gold example from the prompt. |
| Who painted the Mona Lisa? | “The Mona Lisa was painted by Leonardo da Vinci.” | “Vincent van Gogh.” | “Leonardo da Vinci.” |

I excerpted the longer original answers. The original basil and autumn answers hit the 96-token cap. The few-shot version echoed the question every time. I removed those echoes from the table and included them in the word counts below.

## What I learned

**LoRA made the answers more consistently short.** It averaged **4.2 words** across the five questions, compared with **13.6** for the few-shot prompt. Japan is the result I wanted. The model went from a sentence to “Tokyo.”

**The prompt did better on the factual questions.** The original model and the few-shot prompt got all three factual lookups right. LoRA got two right and changed Leonardo da Vinci to Vincent van Gogh. Both methods struggled with the open-ended questions. A short reply can still be wrong or unhelpful.

The training loss fell from **4.68 to 0.016** on the same four training examples. That told me the adapter had learned to predict those example replies. The test questions showed what happened when it had to answer on its own.

For this kind of style change, I'd try a prompt first. I'd test answers for correctness as well as length before deciding whether LoRA helped. This was one small model, one adapter run, one prompt, and five test questions.

## Next step

My next step is to investigate the loss of accuracy after LoRA. I'll start with a larger set of unseen factual questions and look at which answers go from right to wrong.
