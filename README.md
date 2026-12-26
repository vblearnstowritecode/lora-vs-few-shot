# LoRA vs. Few-Shot Prompting

## For Humans

A quick experiment testing whether LoRA or three prompt examples works better for teaching a tiny language model (`LFM2.5-230M`) to give shorter answers.

Both methods cut answer length. The surprise: LoRA nailed the short style, yet overwrote a fact the original model already knew.

| Test question | Original | After LoRA | 3-shot prompt |
| --- | --- | --- | --- |
| Who discovered penicillin? | Alexander Fleming (1928)… | Alexander Fleming. | Alexander Fleming. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | Tokyo. | Tokyo. (+ echoed prompt) |
| Who painted the Mona Lisa? | Leonardo da Vinci. | **Vincent van Gogh.** | Leonardo da Vinci. |
| Avg. length (5 questions) | Hit 96-token cap on 2 | **4.2 words** | 13.6 words |

**Key takeaways:**
- **LoRA won on style:** Training loss dropped from `4.68` to `0.016` in 48 steps (~85s on a laptop CPU), producing crisp 4.2-word answers.
- **Few-shot won on facts:** The original model and 3-shot prompt scored 3/3 on factual lookups; LoRA dropped to 2/3.
- **Try prompts first:** For simple style shifts, test a prompt first and always check factual accuracy alongside length.

Based on the **Get to the point** exercise from the [Hugging Face LoRA Guide](https://huggingface.co/spaces/webgpu-kernels/LoRA-Guide) using [Liquid AI's LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M).

## For Agents

Want to replicate this experiment with exact hyperparameters, prompt examples, and evaluation settings?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
