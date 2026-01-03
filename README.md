# AI_Basics
I will cover the important terminologies here for AI.


Memory in AI Agents - 

When we talk about “memory” in AI systems, we’re really talking about three very different layers — and understanding them is critical when you’re building a solid RAG. 

1. Procedural - 
Choosing the right LLM is part of designing procedural memory.
A huge model may overkill simple RAG needs (cost + latency).
A tiny model may struggle with reasoning or coherence.
So design = balance capability vs simplicity.
In short and crisp statment , procedural memory is what is pre-learned by the LLM, stored in the neural network weights, defining how tokens relate to each other so the model can predict the next one effectively.

2. Episodic Memory — “What the agent has experienced”
This is external, persistent storage — like Mem0 + Postgres.
In a RAG agent, this is critical —
because we search this memory + external knowledge sources BEFORE calling the LLM, so the model reasons over the right context instead of hallucinating.

3. Contextual (Working) Memory — “What the model can see right now”
This is the current prompt / context window during inference(where the LLM uses its learned weights together with the provided input to predict the next token.):
The LLM uses self-attention across this text to predict the next token.
Once the context scrolls out of the window — it’s forgotten.

A great RAG system is not “just call the LLM with a prompt.”
It’s about orchestrating the three memories correctly.
