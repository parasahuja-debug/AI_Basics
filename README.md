# AI_Basics
I will cover the important terminologies here for AI.


# Memory in AI Agents - 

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

-------------------------------------------------------------------------------------------------------------------------------

# The real backbone of AI - Neural Network

Mainly structured math + learned experience. And the better the data, the smarter the network becomes. 

We often do not know what goes behind the scenes and how the model knows, what it knows- when someone asks something. As simple set of weight, predicting smoothly the next possible outcome and thereby forming the entire layer of responses. Neural network, organises the neuron's and weights, combining learned patterns to make predictions, much like a human brain processes inputs to decide an output, without actually ‘understanding’ the problem.

In nutshell - Neural network consisting of many neuron or one, helps form a needful reply to a specific problem.

But a lot happens behind the scenes - 
Initialisation process of Neural network - the network architecture first:
>Number of layers (input, hidden, output)
>Number of neurons per layer
>Activation functions
How layers are connected
At this point, weights and biases are initialised randomly.

And then comes the training part, where the initialised weights undergo a layer of epochs consisting of forward propagation, activation , cost , back propagation , and finally ending up to become a trained network.

Takeaway: AI doesn’t memorize rules. It learns patterns in data via weights. When a new query comes in, the network uses its learned weights to make an informed prediction.

--
Let’s suppose I have a query, what will happen eventually to find weights is.

Step1 Inputs: Features that impact the query

Step2 Weights: Random initially, then learned via backpropagation

Step3 Bias: Also learned via backpropagation

Step4 Activation: Adds non-linearity; important for complex problems (Sigmoid, ReLU, Tanh, Softmax)

Step5 Cost Function: Measures deviation between predicted value and truth; higher deviation → higher cost

Step6 Backpropagation: Adjusts weights and bias to minimize cost

Step 6 Hidden Layers: Intermediate layers that learn complex representations


Linear Regression = special neural network with no hidden layer and no activation — predicts numeric outputs directly.

Training Modes:
Stochastic: 1 sample at a time
Mini-batch: Small batches, most common
Batch: Entire dataset

Example to brief above steps - 


Step 1️⃣ Choose inputs (features)
We decide what affects the decision.
Feature	Meaning	Value
Age	Normalized age	0.6
Income	Normalized income	0.8
Input vector:
x=[0.6, 0.8]

Step 2️⃣ Model choice
We choose logistic regression (a neural network with activation).
Model equation:
z=w1​x1​+w2​x2​+b
y^​=σ(z)

Step 3️⃣ Initialize parameters (random start)
w1​=2,w2​=3,b=−1

Step 4️⃣ Forward propagation (raw score)
Multiply inputs with weights:
z=(0.6×2)+(0.8×3)−1
z=1.2+2.4−1=2.6
👉 This is NOT a probability

Step 5️⃣ Apply activation function (Sigmoid)
y^​=σ(2.6)=1+e−2.61​≈93%

Interpretation:Model predicts 93% probability customer will buy insurance

📌 Activation converted a raw score into probability

Step 6️⃣ Ground truth (actual label)
Customer	Bought insurance?
This one	YES → 1

Step 7️⃣ Cost function (Binary Cross-Entropy)
Cost
Cost=−[ylog(y^​)+(1−y)log(1−y^​)]
=−[1⋅log(0.93)]≈0.07
Low cost → good prediction ✅

Step 8️⃣ Backpropagation (intuition)
Prediction slightly less than 1
Increase weights slightly
Reduce future error
Weights update:
w=w−η∂w/∂J
​
​Step 9️⃣ Repeat for many customers (training)
After many examples:
Weights stabilize
Model learns patterns


Mainly , Neural network consisting of many neuron or one

1️⃣ Neural network = many neurons
True for almost all practical neural networks
A neural network is a collection of neurons arranged in layers
Input layer → hidden layer(s) → output layer
Each neuron has its own weights, bias, activation
Layers of neurons allow the network to capture complex patterns

2️⃣ Can a neural network be just one neuron?
✅ Yes, in very simple cases:
Linear regression
Logistic regression
Single-neuron perceptron
In this case:
1 neuron = 1 neural network
It can only capture very simple patterns (linear or basic non-linear)


Do keep in mind , Neural Network exists before training ?

1️⃣ Neural network exists before training
You define the network architecture first:
Number of layers (input, hidden, output)
Number of neurons per layer
Activation functions
How layers are connected
At this point, weights and biases are initialized randomly.
📌 The neural network is already “assigned” — it just doesn’t know anything yet.

2️⃣ Training = assigning meaning to weights
Forward propagation → compute outputs
Cost → measure error
Backpropagation → adjust weights
During training:
Weights and biases are updated gradually to encode knowledge.
After training: the same neural network now has learned weights
These weights are what the network “knows”

| Step            | What exists          | What is learned                    |
| --------------- | -------------------- | ---------------------------------- |
| Before training | Network architecture | Random weights & bias              |
| During training | Network + data       | Optimized weights & bias           |
| After training  | Trained network      | Knowledge stored in weights & bias |

-----------------------------------------------------------------------------------------------------------------------
# Understand transformer - what goes around LLM and its generation.

Transformers is a kind of neural network.
Each model like GPT,Claude works on Transformer Architecture.
In a RAG setup, the system prompt, user query, and retrieved documents are concatenated into a single token sequence. The sequence is tokenized and converted into embeddings, forming a tensor of shape [sequence_length × hidden_dimension].
All the values (system prompt_user query+relevant document form a single vector which is called Tensor.
This tensor passes through multiple transformer layers, each with its own fixed, learned parameters.
As the tensor flows through layers, representations are progressively transformed, and properties like syntax, semantics, and context emerge naturally across depth — not because layers are explicitly assigned tasks, but because this helps minimize prediction error during training.

Ex - lets take an analogy - if a model is composed of 80 layers(80 layers of different parameters for evaluation)
where 1-30 layers of the model are grammar understanding
30-60 layers are understanding the sentence formation
60-80 layers form the context out of the input and thereby generating a response.

-----------------------------------------------------------------------------------------------------------------------

# What goes inside the layers -

Layers has some weights (learned during the training - specially through backpropogation in Neural Network which helps to reduce the loss/cost) - See neural network above.
Input goes in - it meets majorly
1. Attention
   1. Single Head (input is looked at from one perspective only) Attention Is All You Need (Original Transformer),Performer,Reformer
   2. Multi Head (input is looked at from multiple perspectives or different pair of word at one point in time) GPT,Claude
3. Feed Forward Neural Network

**Each layer has Attention and FFNN (with Residual Combination and Layer Normalisation remaining the same)**

1. Attention - Inside Attention there are
   1. Query , key , Value vector (for each word) - Made by learned weights (Qw,Kw,Vw) multiply with input.
   2. Dot product(nothing but Attention Score) - Query * Key - Qeachword *Kallother word -- find how relevant each word is to other words.
   3. Attention Score normalized by softmax function - form Attention weights(normalised Attention score).
   4. Combined attention of each word is the output

2. Residual Combination - input of attention  + output of attention
3. Layer normalisation - helps bring stability (helps reduce risk of gradient exploding)

4. FFNN - Has two linear transformation + Activation Function
   1. First Linear transformation - takes input of Attention and expands the input dimension
   2. RELU - brings nonlinearity and understand complex relationship
   3. Second Linear transformation - brings the dimension back to the original input dimension

5. Residual Combination - input of FFNN + output of FFNN
6. Layer normalisation - helps bring stability (helps reduce risk of gradient exploding)

-----------------------------------------------------------------------------------------------------------------------

Vector DB - 

# Storage and Its Role in AI: Why It Matters

In AI, storage isn’t just about keeping data—it’s about how you store(HNSW,IVF,Flat,IVF-Flat,IVF-PQ), structure, and retrieve it efficiently.

The choices you make around storage impact two major factors:
- Maintenance -> how easy it is to manage your data. Some Vector DB offers zero ops while some demand huge operation.
- Scale -> how well your system grows with your data. A large volume of Vector storage or a small amount of.

**Vector DB**
1. Milvus - High maintenance/Very High Scale
2. Pinecone - No maintanence/High Scale
3. Qdrant - Medium Maintanence/High Scale
4. Chroma - Local Dev/Low Scale

Decision-making becomes easier when you truly understand your environment, your enterprise, and especially your data.
Understanding if you need high volume of data, if you want high recall(more right answers), low latency(easy retireval)

Once that’s clear, the next layer is the math behind storage and retrieval:
   - Which data structures to use based on your target latency and recall - HNSW(graph based),IVF(cluster/storage),Flat(high recall as whole query is searched),IVF-Flat(cluster but same query finding), IVF-PQ(compressed cluster)
   - Which similarity metrics to choose for your specific data type - Cosine(text embeddings),Euclidean L2(image/diagram),Product(Prenormalised Vectors-Size is same across or not crossed the line)

Choosing the right structure isn’t about brute force, it’s about smart engineering to meet requirements efficiently.

**A common challenge in AI product development:**
   - Product owners want higher recall (accuracy)
   - Developers want lower latency (speed)
Bridging this gap requires a clear understanding of both: the requirements and the tools you use to meet them.

Ultimately, honoring the requirement gathering process helps you pick the right database, the right storage design, and the right query strategy—ensuring your AI system is both fast and accurate.

**Whole Architecture -**
1. Process of Insert
Input(Vectors) - HNSW/IVF/others (ef_construction - find how many to ask before getting to right place) - ANN to find the closest one(where to sit the incoming vector) -push the data
2. Process of Retrieval 
Query(vectors) - HNSW/IVF/others (ef_search/nprobe - to scan the space where the serach should happen) - ANN to find the closest partners- Similarity Metrics to find the right partners - return the data

-----------------------------------------------------------------------------------------------------------------------

# Context Window -

From Stateless to Stateful: Rethinking LLMs and Agents

One of the biggest mistakes we make with LLMs is assuming they can handle everything on their own - that intelligence alone will magically produce the right answers.

**In reality, the real challenge is orchestration.

Building an agent and getting some response out of it is easy.
But making those responses correct, consistent, and context-aware is where the real complexity lies.

This problem exists even with the most well-known LLMs:
1. Bigger models still need strong orchestration to perform at a pro level.
2. Smaller models also need orchestration, just with tighter constraints.
The model size changes, but the problem doesn’t.

At the core of it all is context handling:
- The context window is finite.
- Filling it with the right information matters more than filling it with more information.
- Poor context management leads to hallucinations, latency, and irrelevant answers.

This is where statefulness comes in:
- Conversation summaries
- Explicit state and decision tracking
- Selective memory resurfacing
- Retrieval-based context injection (RAG)

Latency, cost, accuracy, and relevance are all orchestration problems, not model problems.
LLMs are powerful but....

-----------------------------------------------------------------------------------------------------------------------

# Cost and How It Affects AI Agents 

We often hear:
“Just download the model and host it locally, it’s free.”

That’s only partially true.
The model file may be free, but running an agent is never free. The real cost hides in the setup and execution.
Even a small query on a local LLM can involve millions of mathematical operations. Every token processed consumes real resources.

Resources = Cost

Cost that matter most - 
1. Performance Cost - Latency / Throughput / Agent orchestration overhead
This cost shows up as slow responses, limited concurrency, or the need for more GPUs.
Lies within the system.

2. Monetary Cost - GPUs / servers / CPU, RAM, VRAM / Ops and maintenance
This is usually paid per day or per month, not per query.
Lies when we are needing resources.
In OpenAI, Claude, the cost is per token, per query and actually really high with all the servers/hardware cost included, but then it eases up quality.

But yes, once you have the required GPUs:
- Performance stabilizes
- Latency improves
- The infra bill still exists

Cost optimization is not about choosing cheap vs expensive.
It’s about using the right resource at the right place.

There is always a tradeoff:
- Quality vs cost
- Latency vs accuracy
- Flexibility vs throughput

Ignoring this tradeoff doesn’t remove the cost- it just moves it elsewhere. Choose your way out wisely.

-----------------------------------------------------------------------------------------------------------------------
## Prompting: A Core Concept in AI Engineering

Prompting is the backbone of the AI engineering ecosystem.
Every part of an AI system derives its intent, behavior, and meaning from the prompt.
Name any layer—reasoning, safety, routing, memory, or tools—and prompting is already there.

### Why Prompting Matters

The power of prompting makes it easier to:

1. Understand the process by clearly defining tasks and reasoning paths.
2. Restrict behavior and keep systems safe using constraints and guardrails.
3. Initiate correct responses aligned with user intent.
4. Provide contextual meaning to raw inputs.
5. Identify and route to the right resource (tools, APIs, retrieval systems).
6. Summarize and reason over entire conversations.

Diving into AI is incomplete without diving into prompting.
Prompting is both a technical discipline and an art—often underestimated until its impact is fully realized.

Almost divine in nature:
- Destroyer of ambiguity
- Saviour of intent
- Protector through constraints
- The binding force across all components

While computers operate on binary, prompting enables natural human interaction with machines.

It keeps systems grounded.
It keeps behavior up to date.
It keeps interactions safe.

You no longer program through code alone.
You program through text, intent, and structured thought.

---

## Prompting Types with Examples

### 1. Instruction Prompting
    Summarize the following text in 3 bullet points.

### 2. Zero-shot Prompting
    Classify the sentiment of the following review as Positive, Negative, or Neutral.
    Review: "The product works as expected."

### 3. Few-shot Prompting
    Review: "Amazing quality and fast delivery" → Positive
    Review: "Not worth the price" → Negative
    Review: "The product works as expected" →

### 4. Chain-of-Thought Prompting
    Solve the problem step by step and explain your reasoning before giving the final answer.

### 5. Structural Prompting
    Return the output in JSON format with the following fields:
    - decision
    - reasoning
    - confidence

### 6. Contextual Prompting
    Using only the context below, answer the question.

    Context:
    <insert retrieved documents here>

    Question:
    What are the key risks mentioned?

### 7. Role / Persona Prompting
    You are a senior software architect.
    Explain the difference between monolith and microservices to a beginner.

### 8. Self-critic Prompting
    Answer the question, then review your answer and correct any mistakes or gaps.

### 9. Tool-augmented Prompting
    If the question requires real-time data, call the search tool.
    If calculation is required, call the calculator.
    Otherwise, answer directly.

-----------------------------------------------------------------------------------------------------------------------


# Understanding an Enterprise-Grade Agentic Workflow (Layman Friendly)

This document explains **how an agentic workflow is structured**, what each component does,
and how everything fits together when we scale from a simple setup to an enterprise-grade system.

You eventually would land onto this solution -

Developer Mindset While Converging
1st release - Start small (L2 ReAct loop) → quickly validate reasoning & execution
2nd release release - Add Planner → enable multi-step tasks
3rd release - Add Critic / Validator → ensure correctness & compliance
4th release - Add Memory / RAG → allow persistent context
5th release - Add Orchestrator / Multi-agent layer → scale for enterprise complexity


The goal is clarity, not jargon.

---

## Big Picture (One Line Summary)

An agentic workflow is **not one LLM doing everything**.
It is a **system** where:
- LLMs think and reason
- Code executes and controls flow
- Validators ensure correctness
- Memory stores approved knowledge
- An orchestrator keeps everything aligned

---

## Core Components (Plain English)

### 1. Orchestrator (Top-Level Manager)
- Entry point for every user request
- Decides *what* needs to happen and *in what order*
- Calls Planner, Executor, Critic, Memory, and other agents
- Handles retries, failures, parallel tasks

- Think of it as a **project manager**.

---

### 2. Planner (LLM)
- Takes the user request
- Breaks it into steps (a plan)
- Does NOT execute anything
- Just thinks and structures the work

Example:
- Step 1: Fetch data
- Step 2: Analyze data
- Step 3: Summarize results

- Think of it as an **architect**.

---

### 3. Executor Runtime (Code, NOT an LLM)
- This is actual application code
- Receives the plan from Planner
- Executes steps one by one
- Calls tools, APIs, databases
- Calls the Critic after execution
- Manages state and flow

- Think of it as the **worker who follows instructions**.

Important:
- Executor Runtime exists **even when Orchestrator is present**
- Orchestrator manages Executors, Executors do the work

---

### 4. Step Reasoning LLM (Optional)
- Sometimes a step needs reasoning before execution
- Executor Runtime may call an LLM to decide:
  - Which tool to use
  - How to format parameters

- This LLM only helps with thinking, never with execution.

---

### 5. Critic / Validator (LLM or Rules)
- Checks if the output is correct, safe, compliant
- Approves or rejects results
- Does NOT modify data
- Does NOT call Planner directly

- Think of it as **quality control**.

Important:
- Critic is always called by the **Executor Runtime**
- Never by the Planner

---

### 6. Memory / RAG (Passive Storage)
- Stores approved information only
- Used for context in future requests
- Does not run LLMs
- Read by Planner or Executor when needed

- Think of it as a **verified notebook**.

Rule:
- Memory updates happen **only after Critic approval**

---

## Full Flow (Step-by-Step)

1. User sends request
2. Orchestrator receives request
3. Orchestrator calls Planner (LLM)
4. Planner returns a plan
5. Orchestrator sends plan to Executor Runtime
6. Executor Runtime loops through steps:
   - (Optional) Calls LLM for step reasoning
   - Executes tool / API
   - Calls Critic to validate output
   - If approved → continue
   - If rejected → notify Orchestrator
7. Orchestrator may trigger re-planning if needed
8. Approved results are written to Memory
9. Final response is sent to UI

---

## Visual Call Hierarchy (Text Diagram)

User
  
  ↓
  
Orchestrator
  
  ↓


Planner (LLM)
  
  ↓

Executor Runtime (Code)
  ├── Step Reasoning LLM (optional)
  ├── Tool / API
  └── Critic (LLM or rules)
        ↓
      Approval / Rejection

  ↓

Memory (after approval)

  ↓

UI Response

---

## Why This Structure Works for Enterprise

- Clear separation of responsibilities
- LLMs reason, code executes
- Validation prevents bad data
- Memory stays clean and trusted
- Orchestrator allows scaling and parallelism
- Easy to debug, audit, and extend

---

## Key Mental Model

- LLMs are **brains**
- Executor Runtime is **muscle**
- Critic is **quality assurance**
- Memory is **trusted storage**
- Orchestrator is **control tower**

This separation is what makes agentic systems reliable at scale.

---
##Another flow

**Orchestrator-Led Multi-Agent Pipeline** is an agentic architecture where a central orchestrator governs planning, execution, validation, and memory through specialized agents. LLMs are embedded within agents for reasoning and validation, while execution and flow control remain deterministic and auditable

1. Orchestrator recieves the input(main LLM)
2. Sends to Planner Agent for Planning(LLM involved- for reasoning and Plan)
3. Planner returns to Orhchestrator
4. Orchestrator sends to Action Agent
5. Action Agent (Agent LLM that routes)
   Calls MCP server(internal LLM or just tools)
   Calls RAG agent(internal LLM)
6. Action Agent returns data back to Orchestrator
7. Orchestrator sends it to Critic Agent for Validation(LLM involved)
8. Critic Agent approves/rejects response back to Orchestrator
9a. Orchestrator if gets approve sends to 
   Memory agent (Async)
   Response to UI
9b. Orchestrator if gets rejects sends to
   Replanning

There are other Agentic workflows as well where :
1. Executor Runtime controls the whole process - running tools and calling LLM for reasoning and then formulates response
2. LLM that does it all - calling tools and orchestrating response

------------------------------------------------------------------------------------------------------------------------------------
