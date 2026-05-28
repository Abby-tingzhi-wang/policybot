"""
PolicyBot - RAGAS Evaluation
Measures: faithfulness, answer_relevancy, context_precision
"""

import os
import json
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ingestion import load_vectorstore

load_dotenv()

# --- Evaluation Dataset ---
# 10 Q&A pairs based on the uploaded PDF documents
EVAL_DATA = [
    {
        "question": "What is land tax in Victoria?",
        "ground_truth": "Land tax in Victoria is an annual tax assessed on the unimproved value of land owned on 31 December each year. A progressive scale of rates applies, with higher values attracting higher rates."
    },
    {
        "question": "What is the Commercial and Industrial Property Tax rate?",
        "ground_truth": "The Commercial and Industrial Property Tax is set at a flat rate of one percent of the property's unimproved land value per annum, with no tax-free threshold."
    },
    {
        "question": "When did the Commercial and Industrial Property Tax reform commence?",
        "ground_truth": "The Commercial and Industrial Property Tax reform commenced on 1 July 2024."
    },
    {
        "question": "What is the absentee owner surcharge rate in Victoria from 2024?",
        "ground_truth": "From the 2024 land tax year, the absentee owner surcharge in Victoria is 4% of the site value, in addition to standard land tax."
    },
    {
        "question": "How many homes does Victoria plan to build over the next decade?",
        "ground_truth": "Victoria's Housing Statement sets a target to build 800,000 homes over the next decade."
    },
    {
        "question": "What is the Vacant Residential Land Tax rate?",
        "ground_truth": "The Vacant Residential Land Tax rate is 1% in the first year of vacancy, 2% in the second consecutive year, and 3% in the third and subsequent consecutive years."
    },
    {
        "question": "What is the Foreign Purchaser Additional Duty rate in Victoria?",
        "ground_truth": "The Foreign Purchaser Additional Duty is currently 8% of the dutiable value of the property, applied on top of the standard duty rate."
    },
    {
        "question": "What is Capital Gains Tax?",
        "ground_truth": "Capital Gains Tax is a tax on the net gain on the disposal of a CGT asset. The gain is added to income and paid as part of the income tax system."
    },
    {
        "question": "What is the Windfall Gains Tax rate for uplifts of $500,000 or more?",
        "ground_truth": "For uplifts of $500,000 or more resulting from rezoning, a Windfall Gains Tax rate of 50% applies to the total uplift."
    },
    {
        "question": "What is the transition loan for Commercial and Industrial Property Tax?",
        "ground_truth": "The transition loan is a government-facilitated loan available to eligible first purchasers of qualifying commercial or industrial properties, allowing them to spread their final stamp duty payment over 10 years."
    },
]


def run_evaluation():
    """Run RAGAS evaluation and return metrics."""
    print("Loading vector store...")
    vectorstore = load_vectorstore()

    print(f"Running evaluation on {len(EVAL_DATA)} questions...\n")

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for item in EVAL_DATA:
        question = item["question"]
        ground_truth = item["ground_truth"]

        # Retrieve context
        docs = vectorstore.similarity_search(question, k=3)
        context = [doc.page_content for doc in docs]

        # Generate answer using LLM
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        context_str = "\n\n".join(context)

        messages = [
            SystemMessage(content="Answer the question based only on the provided context. Be concise."),
            HumanMessage(content=f"Question: {question}\n\nContext:\n{context_str}")
        ]
        response = llm.invoke(messages)
        answer = response.content

        questions.append(question)
        answers.append(answer)
        contexts.append(context)
        ground_truths.append(ground_truth)

        print(f"✓ {question[:60]}...")

    # Build RAGAS dataset
    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    # Run RAGAS evaluation
    print("\nRunning RAGAS metrics...")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    # Save results
    results_dict = {}
    for metric in ["faithfulness", "answer_relevancy", "context_precision"]:
        val = results[metric]
        if isinstance(val, list):
            valid = [v for v in val if v is not None and str(v) != "nan"]
            results_dict[metric] = round(sum(valid) / len(valid), 4) if valid else "N/A"
        else:
            try:
                results_dict[metric] = round(float(val), 4)
            except:
                results_dict[metric] = "N/A"

    with open("./eval/eval_results.json", "w") as f:
        json.dump(results_dict, f, indent=2)

    print("\n=== RAGAS Evaluation Results ===")
    for metric, score in results_dict.items():
        print(f"{metric}: {score}")
    print(f"\nResults saved to ./eval/eval_results.json")

    return results_dict


if __name__ == "__main__":
    run_evaluation()
