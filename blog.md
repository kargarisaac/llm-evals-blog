# TL;DR

Benchmarks alone don’t tell you if an LLM will help your users and it is also unlikely that you can even find a benchmark for your specific task and use case. That's why you need to evaluate on the task you actually ship, stress-test for robustness, check interpretability signals, verify ethical alignment, and keep evaluating over time. Below is a compact, end-to-end example: an agentic RAG customer-support helper built with **DSPy ReAct** and evaluated with **LLM-as-a-judge** on rubrics like **faithfulness** and **actionability**, using both **BM25** and **vector** retrieval. We also show how to log results for ongoing monitoring.

\[Introduction]
This post focuses on **practical evaluation** for production LLM and agentic systems, using a customer-support use case. In order to be able to show the flow from start to end, we use open source tools and datasets.

---

## H2: Real-World Task Evaluation

### Why traditional benchmarks fail to capture real-world complexities

One of the main problems of the public leaderboards and benchmarks is that they are like static test sets are prone to training-data contamination. In addition, they don’t reflect your company's policies, tone, or even the messy variety of your user requests in your specific domain and use case. 

### How to construct a realistic, scenario-based evaluation

In order to start building a proper evaluation system and dataset for your use case, start with a **small, labeled slice of your domain** that mirrors production. To show this process, we consider a use case of customer support, and we’ll use 20 examples from Bitext’s customer-support dataset, splitting 10 for “dev/train” (to shape prompts/agent behavior) and 10 for “eval.” *(dataset: [Bitext customer-support LLM chatbot dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset))*.
This kind of datasets can be started to built when a developer in your team starts working on the project. Or if you have some records and logs from your previous system, if you have any. But building a small set of examples for the task you are building an LLM system for, could be the starting point and you can expand it step by step as you move forward.

We’ll build an **agentic RAG** using **DSPy’s ReAct** loop so the model can reason and choose tools. *(ReAct docs: [dspy.ReAct](https://dspy.ai/api/modules/ReAct/))*.

### Flow: agentic RAG for support (dual retrievers)

```mermaid
flowchart TD
  A[User question] --> B[ReAct Agent]
  B --> C[BM25/Vector search]
  C --> E[Top k snippets]
  E --> B
  B --> F[Grounded answer + citations]
```

### Step-by-step code

**1) Install & configure**

```bash
uv init
uv add dspy datasets sentence-transformers scikit-learn rank-bm25 neptune
```

```python
import os, dspy
# Configure an LM available via LiteLLM providers; OpenAI example shown.
# See DSPy LM guide: https://dspy.ai/learn/programming/language_models/
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
lm = dspy.LM("openai/gpt-4o-mini")
dspy.configure(lm=lm)
```

*(LM config refs: [Language Models](https://dspy.ai/learn/evaluation/overview/) and [dspy.LM API](https://dspy.ai/api/models/LM/).)*

**2) Load 20 customer-support samples (10 train/dev, 10 eval)**

For the dataset, we use the Bitex customer support dataset as an example. But you can build your own dataset with the same format.

```python
from datasets import load_dataset
raw = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    split="train[:20]"
)

def row_to_pair(r):
    return dict(question=r["instruction"], reference=r["response"],
                intent=r.get("intent",""), category=r.get("category",""))

pairs = [row_to_pair(r) for r in raw]
train_pairs = pairs[:10]  # for crafting/compiling
eval_pairs  = pairs[10:]  # for final evaluation
```

Let's look at one of the datapoints:

```bash
{'question': 'question about cancelling order {{Order Number}}',
 'reference': "I've understood you have a question regarding canceling order {{Order Number}}, and I'm here to provide you with the information you need. Please go ahead and ask your question, and I'll do my best to assist you.",
 'intent': 'cancel_order',
 'category': 'ORDER'}
```

As we see, there are some other fields like `intent` and `category` as well which can be helpful to make the system more sophisticated. For example, you can use them in your vector search to limit the search based on the intent, or have different subagents each expert in one type of intent or category. Here we only use the `question` and `reference` for simplicity. 


*(dataset: [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)).*

**3) Build hybrid retrieval: BM25 + vector**
Nect we buld two tools for the agent. A vector search tool and a BM25 search tool for fast lexical search.
BM25 is a strong lexical baseline *(BM25 review: [Robertson & Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf); Python lib: [rank\_bm25](https://github.com/dorianbrown/rank_bm25))*.

```python
import re, numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

# Lightweight "KB" from our small dev slice
kb_docs = [f"{p['question']} || {p['reference']}" for p in train_pairs]

def tok(x): return re.findall(r"\w+", x.lower())
bm25 = BM25Okapi([tok(doc) for doc in kb_docs])

# Dense vectors
embedder = SentenceTransformer("all-MiniLM-L6-v2")
doc_vecs = embedder.encode(kb_docs, normalize_embeddings=True)
nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(doc_vecs)

def bm25_search(query: str, k: int = 3) -> str:
    """Return top-k snippets via BM25 (lexical)."""
    scores = bm25.get_scores(tok(query))
    idxs = np.argsort(scores)[::-1][:k]
    return "\n\n".join(kb_docs[i] for i in idxs)

def vector_search(query: str, k: int = 3) -> str:
    """Return top-k snippets via dense vectors."""
    qv = embedder.encode([query], normalize_embeddings=True)
    dists, idxs = nn.kneighbors(qv, n_neighbors=k)
    return "\n\n".join(kb_docs[i] for i in idxs[0])
```

**4) Wrap tools in a DSPy ReAct agent**
We declare a **Signature** and give the agent both search tools. *(ReAct module: [dspy.ReAct](https://dspy.ai/api/modules/ReAct/); Tools guide: [Tools in DSPy](https://dspy.ai/learn/programming/tools/)).*

```python
class SupportQA(dspy.Signature):
    """Answer customer-support questions grounded in retrieved snippets."""
    question: str = dspy.InputField()
    answer:   str = dspy.OutputField(desc="Concise, step-by-step, grounded answer.")

react_agent = dspy.ReAct(
    signature=SupportQA,
    tools=[bm25_search, vector_search],
    max_iters=4
)

# Quick smoke test
test_q = eval_pairs[0]["question"]
print(f"- Question: {test_q}\n\n")
print(f"- Gold answer: {eval_pairs[0]['reference']}\n\n")
print(f"- Agent's answer: {react_agent(question=test_q).answer}\n\n")
```

```bash
- Question: i dont know what to do to cancel order {{Order Number}}


- Gold answer: I've taken note that you're unsure of the cancellation process for your order with the order number {{Order Number}}. Don't worry, I'm here to help you! To cancel your order, please follow these steps:

1. Sign into Your Account: Access our platform by signing in to your {{Online Company Portal Info}}. 
2. Find Your Order: Once logged in, navigate to your '{{Online Order Interaction}}' or '{{Online Order Interaction}}' tab to locate the order with the order number {{Order Number}}.
3. Initiate Cancellation: Click on the order and look for the option labeled '{{Online Order Interaction}}'. Select this option to initiate the cancellation process.
4. Confirm Cancellation: The system might prompt you to confirm the cancellation. If so, kindly provide the necessary information to proceed.
5. Review Cancellation Details: After confirming, you will receive a cancellation confirmation with the relevant details. Make sure to review it for your records.

If you encounter any difficulties or have further questions, please don't hesitate to contact our dedicated support team. You can reach them during {{Customer Support Hours}} at {{Customer Support Phone Number}} or through the Live Chat on our website at {{Website URL}}. We're committed to providing the best assistance to ensure your satisfaction.


- Agent's answer: To cancel your order {{Order Number}}, please follow these steps:

1. Sign in to your account on our online portal.
2. Navigate to the "Order History" section.
3. Find the order with the order number {{Order Number}}.
4. Click on the cancellation option associated with that order.
5. Confirm the cancellation by following any prompts.

If you need further assistance, feel free to contact our customer support during business hours at {{Customer Support Phone Number}} or use the Live Chat feature on our website {{Website URL}}.
```

Seems quite good. Let's look at the agent's traces as well to see how it did the job:
```bash
System message:

Your input fields are:
1. `question` (str): 
2. `trajectory` (str):
Your output fields are:
1. `reasoning` (str): 
2. `answer` (str): Concise, step-by-step, grounded answer.
All interactions will be structured in the following way, with the appropriate values filled in.

[[ ## question ## ]]
{question}

[[ ## trajectory ## ]]
{trajectory}

[[ ## reasoning ## ]]
{reasoning}

[[ ## answer ## ]]
{answer}

[[ ## completed ## ]]
In adhering to this structure, your objective is: 
        Answer customer-support questions grounded in retrieved snippets.


User message:

[[ ## question ## ]]
i dont know what to do to cancel order {{Order Number}}

[[ ## trajectory ## ]]
[[ ## thought_0 ## ]]
I need to find information on how to cancel an order, specifically for the given order number. I will perform a search to retrieve relevant snippets that provide guidance on the cancellation process.

[[ ## tool_name_0 ## ]]
bm25_search

[[ ## tool_args_0 ## ]]
{"query": "how to cancel order", "k": 3}

[[ ## observation_0 ## ]]
I need to cancel purchase {{Order Number}} || I understood that you need assistance with canceling your purchase with the order number {{Order Number}}. We apologize for any inconvenience this may have caused. To initiate the cancellation process, please follow these steps:

1. Sign in to your account: Visit our {{Online Company Portal Info}} and login using your credentials.
2. Access your order history: Once logged in, navigate to the "{{Online Order Interaction}}" or "{{Online Order Interaction}}" section.
3. Locate the purchase: Look for the order with the specific order number {{Order Number}}.
4. Cancel the purchase: Click on the "{{Online Order Interaction}}" option associated with the purchase.
5. Confirm the cancellation: Follow any further prompts or questions from the system to finalize the cancellation.

If you encounter any difficulties or have further questions, our dedicated team is available to assist you. You can reach us during {{Customer Support Hours}} at {{Customer Support Phone Number}} or through the Live Chat feature on our website {{Website URL}}. We appreciate your understanding and value your satisfaction.

I cannot afford this order, cancel purchase {{Order Number}} || I'm sensitive to the fact that you're facing financial difficulties and need to cancel your purchase with the order number {{Order Number}}. We're here to assist you with that, and I appreciate your transparency in sharing your situation with us. Let's proceed with the cancellation process:

1. Access Your Account: Log in to our {{Online Company Portal Info}}.
2. Locate Your Order History: Once you're logged in, navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.
3. Find the Relevant Purchase: Look for the purchase associated with the order number {{Order Number}} and click on it.
4. Initiate the Cancellation: Within the purchase details page, you should see an option labeled '{{Online Order Interaction}}'. Please select this option.
5. Confirm Cancellation: The system may prompt you for confirmation or ask a few questions for feedback. Please complete these steps.

If you encounter any difficulties or have further questions along the way, our team is ready to assist you. Reach out to us during {{Customer Support Hours}} at {{Customer Support Phone Number}} or via Live Chat on our {{Website URL}}. We value your satisfaction and understand that situations can change.

I can no longer afford order {{Order Number}}, cancel it || I pick up what you're putting down that you're in a situation where you can no longer afford to proceed with order {{Order Number}}. We're here to assist you in canceling the order and finding a suitable solution. Kindly follow the steps below:

1. Log into Your Account: Access your {{Online Company Portal Info}} by signing in.
2. Locate Your Order: Navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.
3. Identify the Specific Order: Look for order number {{Order Number}} and click on it.
4. Initiate Cancellation: Within the order details, you'll find the option to '{{Online Order Interaction}}'. Please select it to begin the process.
5. Confirm the Cancellation: The system might prompt you for confirmation or ask for feedback. Please provide the necessary information to proceed.

Please remember that our dedicated team is always available to help you explore alternative options or discuss any concerns you may have. Feel free to reach out during {{Customer Support Hours}} at {{Customer Support Phone Number}} or through the Live Chat feature on our {{Website URL}}. We value your satisfaction and are committed to providing the assistance you need.

[[ ## thought_1 ## ]]
I have retrieved relevant information on how to cancel an order, including the steps involved in the process. Now, I need to finalize the response to the customer by providing them with the cancellation steps and contact information for further assistance.

[[ ## tool_name_1 ## ]]
finish

[[ ## tool_args_1 ## ]]
{}

[[ ## observation_1 ## ]]
Completed.

Respond with the corresponding output fields, starting with the field `[[ ## reasoning ## ]]`, then `[[ ## answer ## ]]`, and then ending with the marker for `[[ ## completed ## ]]`.


Response:

[[ ## reasoning ## ]]
To cancel your order with the order number {{Order Number}}, you need to follow a series of steps on the company's online portal. This involves logging into your account, accessing your order history, locating the specific order, and then initiating the cancellation process. If you encounter any issues, customer support is available to assist you.

[[ ## answer ## ]]
To cancel your order {{Order Number}}, please follow these steps:

1. Sign in to your account on our online portal.
2. Navigate to the "Order History" section.
3. Find the order with the order number {{Order Number}}.
4. Click on the cancellation option associated with that order.
5. Confirm the cancellation by following any prompts.

If you need further assistance, feel free to contact our customer support during business hours at {{Customer Support Phone Number}} or use the Live Chat feature on our website {{Website URL}}.

[[ ## completed ## ]]
```

We can clearly see how the agent thinks, selects the BM25 search tool and does the retrieval and then finishes the task and generates the answer.

**5) Define evaluation rubrics with LLM-as-a-judge**
In order to evaluate your LLM application, based on the budget you have in terms of humans, time, and money, you can do it in different ways. Some examples are:
- Use a human in the loop to check the system's output and evaluate it based on some rubrics you define. This human can be the developer building the system, or a domain expert if the task is not in a usual domains, or a mix of both.
- If the rubrics you define and the domain is in a way that the system's output can be validated by matching to a gold answer like code or option selection, for example, you can build a deterministic workflow to evaluate the system's responses. 
- If the output is a bit open and not verifiable easily, you need a human or one or multiple LLMs to do the evaluation and act as the judge.

LLM-as-a-judge is a new concept that usually people use in their applications in the training or inference time. We can categorize how LLMs are used as judges in many ways, here we categorize them in two ways[LLMs-as-Judges: A Comprehensive Survey on LLM-based Evaluation Methods](https://arxiv.org/abs/2412.05579): 
- Based on their functionality—what roles LLMs play as judges
- By their system design—how these LLMs are structured and interact to perform evaluations.
- Based on how the Judge(s) see the data-is it a single, or a pair, or a list of responses to be judged?!

[Figure 3 from https://arxiv.org/pdf/2412.05579]

For the categorization based on the functionality, LLMs can have diverse functions when acting as judges, extending beyond mere assessment to active participation in model development and data creation. These functionalities include[LLMs-as-Judges: A Comprehensive Survey on LLM-based Evaluation Methods](https://arxiv.org/abs/2412.05579):

*   **Performance Evaluation**: This is the most fundamental use case, where LLMs assess the quality of responses or the overall capabilities of other AI models. When evaluating responses, LLMs focus on attributes or rubrics like faithfullness, accuracy, relevance, coherence, and fluency for specific tasks, such as dialogue generation or summarization. Or any other metric or rubric that you are interested based on your task. For model evaluation, LLMs assess comprehensive abilities across a range of domains, including coding, instruction-following, and complex reasoning.
*   **Model Enhancement**: Here, LLMs act as crucial components in improving the performance of other models throughout their lifecycle, either training or inference.
    *   **Reward Modeling During Training**: In reinforcement learning with human feedback (RLHF), LLM judges assign scores to model outputs, guiding the training process toward desired behaviors and ensuring alignment with human values. More recently, the LLM as a judge is also used in the reward function of the RL training to teach the main LLM to reason. 
    *   **Acting as Verifier During Inference**: During the inference phase, LLMs act as verifiers, selecting the most optimal response from several candidates by checking for factual accuracy and consistency in reasoning, or analyze multiple responses from several LLMs or one LLM ran several times and generate a response based on the most common facts and responses from these outputs to generate the final response. 
    *   **Feedback for Refinement**: LLMs provide concrete and actionable feedback on generated outputs, helping to iteratively refine and improve quality by pinpointing weaknesses and suggesting improvements. Here you can again define the metrics and rubrics you are interested in based on your task, and the LLM can provide feedback or route to the final step to generate the answer or route back to one of the previous steps in your system or workflow. This is common in workflows or agentic systems. You can check works like [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366).
*   **Data Construction**: LLMs can significantly streamline and improve the process of data collection and preparation.
    *   **Data Annotation**: LLM judges are employed to efficiently label large, unlabeled datasets, leveraging their natural language understanding and reasoning abilities to generate high-quality annotations, thereby reducing the need for extensive human intervention.
    *   **Data Synthesis**: LLMs create entirely new data, either from scratch or based on existing "seed" data, ensuring that the synthesized data is similar in distribution to real-world data. This enhances model generalization and reduces reliance on sensitive real-world information.

For the categorization based on the system architectures and methodologies, we have some other categories. The architectural choices for LLM-as-Judge systems dictate how models are configured and interact to achieve evaluation goals. These designs offer distinct advantages and address different complexities[LLMs-as-Judges: A Comprehensive Survey on LLM-based Evaluation Methods](https://arxiv.org/abs/2412.05579):

*   **Single-LLM Evaluation System**: This is the most straightforward setup, where a single LLM is tasked with performing all evaluation duties. It is praised for its simplicity in deployment and scalability, making it suitable for tasks that do not demand extensive specialized knowledge. However, its flexibility can be limited in handling complex inputs, and there is a risk of biases if the model is not meticulously trained.
*   **Multi-LLM Evaluation Systems**: This approach involves integrating multiple LLMs that collaborate or compete to conduct evaluations. By combining the strengths of different models, these systems can cover a broader range of evaluation criteria and provide more comprehensive assessments.
    *   **Communication**: This involves dynamic information flow between LLMs, enabling them to share rationales and insights. This can manifest as **cooperation**, where LLMs work together towards a common goal, or **competition**, where LLMs argue or debate to refine outputs, often orchestrated in centralized or decentralized structures.
    *   **Aggregation**: In this non-communicative variant, multiple LLMs independently generate judgments, which are then synthesized into a final decision using methods like majority voting, weighted averages, or prioritizing high-confidence predictions, or even one LLM to use all and generate one final answer.
*   **Human-AI Collaboration System**: This hybrid model combines the efficiency of automated LLM evaluation with the invaluable nuanced judgment and ethical oversight of human evaluators. Humans can either make final decisions or serve as intermediaries who refine model outputs. This system enhances reliability, ensures alignment with ethical considerations, and allows for continuous model improvement through feedback loops, though it generally incurs higher costs and longer evaluation times compared to purely automated systems.

And finally, based on how the judge(s) see the responses that need to be judged[LLMs-as-Judges: A Comprehensive Survey on LLM-based Evaluation Methods](https://arxiv.org/abs/2412.05579):
*   **Pointwise Evaluation**: Assesses individual items in isolation, providing absolute scores or categorical judgments. This approach is straightforward but lacks comparative context.
*   **Pairwise Evaluation**: Compares two items directly, determining which is superior. This method reduces bias but requires multiple comparisons for ranking multiple items.
*   **Listwise Evaluation**: Evaluates and ranks multiple items simultaneously, providing comprehensive ordering but potentially suffering from complexity and inconsistency issues.

Here, we’ll use two separate judges to score **faithfulness** (answer consistent with retrieved context) and **actionability** (clear, steps the user can take). DSPy supports LLM-judged metrics directly *(overview: [Evaluation in DSPy](https://dspy.ai/learn/evaluation/overview/); metrics: [DSPy Metrics](https://dspy.ai/learn/evaluation/metrics/); API: [dspy.Evaluate](https://dspy.ai/api/evaluation/Evaluate/)).*

```python
# Judges as small DSPy modules
class FaithfulnessJudge(dspy.Signature):
    context: str  = dspy.InputField()
    question: str = dspy.InputField()
    answer:  str  = dspy.InputField()
    score:   str  = dspy.OutputField(desc="Float in [0,1] rating factual consistency.")

class ActionabilityJudge(dspy.Signature):
    question: str = dspy.InputField()
    answer:  str  = dspy.InputField()
    score:   str  = dspy.OutputField(desc="Float in [0,1] for clarity & usefulness of next steps.")

faith_judge = dspy.ChainOfThought(FaithfulnessJudge)
act_judge  = dspy.ChainOfThought(ActionabilityJudge)

# Build the evalset
devset = [
    dspy.Example(question=p["question"], reference=p["reference"]).with_inputs("question")
    for p in eval_pairs
]

def combined_metric(example, pred, trace=None) -> float:
    # Build an eval context that mirrors what the agent could retrieve
    ctx = bm25_search(example.question, k=3) + "\n\n" + vector_search(example.question, k=3)
    f = faith_judge(context=ctx, question=example.question, answer=pred.answer)
    a = act_judge(question=example.question, answer=pred.answer)
    try:
        fscore = float(str(f.score))
        ascore = float(str(a.score))
    except:
        fscore = 0.0; ascore = 0.0
    return 0.5 * (fscore + ascore)
```

**6) Run the evaluation and log results**

```python
from dspy.evaluate import Evaluate
evaluator = Evaluate(
    devset=devset,
    metric=combined_metric,
    display_progress=True,
    display_table=5
)
result = evaluator(react_agent)
print("Overall score:", result.score)

# Optional: log to Neptune for ongoing tracking & comparisons
import neptune
run = neptune.init_run()  # or pass project/API token env vars
run["eval/overall"] = result.score
for i, (ex, pred, score) in enumerate(result.results):
    run[f"eval/{i}/question"] = ex.question
    run[f"eval/{i}/answer"] = pred.answer
    run[f"eval/{i}/score"] = score
run.stop()
```

*(DSPy Evaluate: [API](https://dspy.ai/api/evaluation/Evaluate/) • Cheatsheet examples for LLM-judge metrics: [DSPy Cheatsheet](https://dspy.ai/cheatsheet/). Neptune background on LLM observability: [Neptune: LLM Observability](https://neptune.ai/blog/llm-observability) and RAG evaluation guidance: [Neptune: Evaluating RAG Pipelines](https://neptune.ai/blog/evaluating-rag-pipelines).)*

> Tip: if you want to push performance, you can later auto-tune this agent with **GEPA** or other DSPy teleprompters on the 10-example dev slice *(GEPA in practice: [Multi-Agent RAG with DSPy & GEPA](https://kargarisaac.medium.com/building-and-optimizing-multi-agent-rag-systems-with-dspy-and-gepa-2b88b5838ce2)).*

---

## H2: Robustness and Generalization Evaluation

### What robustness and generalization mean here

A robust support agent answers correctly when users write colloquially, mistype, switch phrasing, or ask about adjacent intents. Generalization is about holding up on **unseen** but similar scenarios, not just your curated happy path.

### Practical approaches

Use **out-of-domain** (OOD) prompts that differ in surface form and **perturbation-based tests**: misspellings, paraphrases, slot changes, or mild adversarial word swaps. Toolkits like **CheckList** and **TextAttack** formalize this kind of behavioral testing *(CheckList: [ACL’20](https://aclanthology.org/2020.acl-main.442/); TextAttack: [EMNLP-Demos’20](https://aclanthology.org/2020.emnlp-demos.16.pdf); see also **Robustness Gym**: [NAACL’21](https://aclanthology.org/2021.naacl-demos.6.pdf)).* For retrieval, compare dense vs lexical performance on OOD subsets; **BEIR** showed BM25 remains a surprisingly strong baseline across domains *(BEIR: [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)).*

In our example pipeline, add a small “robust eval” pool by paraphrasing 5–10 eval questions, then re-run `Evaluate` and compare scores across subsets. Keep the same judges (faithfulness/actionability) to focus on robustness deltas.

---

## H2: Interpretability and Explainability Assessment

### Why interpretability matters

Support systems must justify actions: which snippets were used, why a refund path was chosen, and whether PII was requested. Clear traces reduce on-call time and make quality reviews faster.

### Methods you can use today

Inspect the **ReAct trajectory** (thoughts, tool calls, tool outputs) to see how the agent reached an answer. DSPy exposes histories for inspection *(see `inspect_history`: [API](https://dspy.ai/api/utils/inspect_history/)).* For RAG-specific explainability, present **retrieved snippets inline** and highlight matched spans. To spot hallucinations, augment your rubric with **SelfCheckGPT-style** checks or external **faithfulness** metrics (e.g., RAGAS) *(SelfCheckGPT: [EMNLP’23](https://aclanthology.org/2023.emnlp-main.557.pdf); RAGAS faithfulness: [docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)).*

---

## H2: Alignment and Ethical Considerations

### Why alignment and societal impact checks are crucial

Customer-facing agents must avoid unsafe advice, protect privacy, and handle harassment or sensitive content appropriately. Alignment techniques like **RLHF** and **Constitutional AI** inform what “good behavior” looks like and how to detect drifts *(RLHF / InstructGPT: [Ouyang et al., 2022](https://arxiv.org/abs/2203.02155); Constitutional AI: [Anthropic](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback) / [arXiv](https://arxiv.org/abs/2212.08073)).*

### Approaches to evaluating alignment

Add **policy compliance** judges (no PII requests, neutral tone, safe escalation paths), refusal quality for out-of-policy asks, and **jurisdiction-specific** checks for sensitive flows. If you ship on AWS like the referenced case study, align your guardrails with the services you use and your internal policies *(case study link: [SageMaker & AWS deployment](https://kargarisaac.medium.com/transforming-customer-support-with-ai-how-we-built-a-scalable-solution-on-sagemaker-and-aws-a12687424e79)).*

---

## H2: Continuous and Long-term Evaluation

### Why continuous eval

Content, prices, and policies change. So do models and retrievers. Evaluation should run **pre-deploy**, **post-deploy**, and **on a schedule**. Treat it like monitoring.

### How to do it in practice

Automate a nightly `Evaluate` on a rotating eval slice; add a weekly robustness suite; track trends and regressions in a centralized tracker. Capture **live user feedback** and sample conversations for periodic human review. Neptune has practical guidance around running RAG evaluations and observability pipelines you can adapt *(Neptune guides: [RAG evaluation](https://neptune.ai/blog/evaluating-rag-pipelines), [LLM observability](https://neptune.ai/blog/llm-observability)).*

```mermaid
flowchart LR
  A[Code/Prompt change] --> B[Pre-deploy Evaluate]
  B -->|pass| C[Deploy]
  C --> D[Online signals: user thumbs, CSAT, escalations]
  D --> E[Nightly/weekly offline Evaluate]
  E --> F[Trend dashboards & alerts]
  F -->|regression| A
```

---

## H2: Expert and user feedback

### Using expert & user feedback as a metric

For support domains, **domain experts** can quickly label actionability, policy compliance, and edge-case handling. Weight their feedback in your metric blend. Capture **user reactions** (thumbs up/down, free-text feedback), route a sample to annotation, and fold that into your eval/dev sets.

### When community-driven evaluations help

For broad capabilities or model selection, public arenas provide diversity and scale. **Chatbot Arena** aggregates human preferences via head-to-head voting and surfaces relative strengths across many prompts *(overview and leaderboard details: [Arena blog](https://lmsys.org/blog/2023-05-03-arena/), [policy/FAQ](https://lmsys.org/blog/2024-03-01-policy/), live site: [lmarena.ai](https://lmarena.ai/)).* Use it to **triage candidates**, then re-test finalists on your **domain-specific** suite.

---

## H2: Conclusion

### The importance of multi-dimensional evaluation for real-world LLM applications

A model that aces public benchmarks may still falter with your users. Real-world reliability comes from multi-dimensional evaluation: **task-grounded** scoring, **robustness** stress tests, **interpretability** checks, **ethical alignment** validation, and **continuous** monitoring.

### Summary of what we covered

We built a small, **agentic RAG** helper for customer support with **DSPy ReAct**, using both **BM25** and **vector** retrieval. We evaluated it with **LLM-as-a-judge** on **faithfulness** and **actionability**, and showed how to log results for tracking and iteration. We connected these techniques to proven practices for robustness, explainability, alignment, and continuous improvement—so your system performs **well** on day one and **keeps** performing as your product evolves.
*(ReAct: [DSPy ReAct](https://dspy.ai/api/modules/ReAct/); Evaluation overview: [DSPy learn/evaluation](https://dspy.ai/learn/evaluation/overview/); Metrics: [DSPy metrics](https://dspy.ai/learn/evaluation/metrics/); Evaluate API: [dspy.Evaluate](https://dspy.ai/api/evaluation/Evaluate/); Dataset: [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset); Case study: [SageMaker & AWS](https://kargarisaac.medium.com/transforming-customer-support-with-ai-how-we-built-a-scalable-solution-on-sagemaker-and-aws-a12687424e79); Optimization idea: [DSPy + GEPA](https://kargarisaac.medium.com/building-and-optimizing-multi-agent-rag-systems-with-dspy-and-gepa-2b88b5838ce2); Community eval: [Chatbot Arena](https://lmsys.org/blog/2023-05-03-arena/).)*

---

*Notes and further reading.*
Arena & contamination rationale *(policy/FAQ)*: [LMSYS post](https://lmsys.org/blog/2024-03-01-policy/). Wild user prompts *(WildBench)*: [arXiv](https://arxiv.org/abs/2406.04770). Behavioral testing *(CheckList)*: [ACL’20](https://aclanthology.org/2020.acl-main.442/). Adversarial testing *(TextAttack)*: [EMNLP-Demos’20](https://aclanthology.org/2020.emnlp-demos.16.pdf). Faithfulness metric *(RAGAS)*: [docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/). Hallucination detection *(SelfCheckGPT)*: [EMNLP’23](https://aclanthology.org/2023.emnlp-main.557.pdf). BM25 background: [Robertson & Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf). Neptune resources on LLM/RAG evaluation: [RAG evaluation](https://neptune.ai/blog/evaluating-rag-pipelines), [LLM observability](https://neptune.ai/blog/llm-observability).
