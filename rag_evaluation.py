from graph_rag import MedicationGraphRAG
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import OllamaModel
from deepeval import evaluate
graph_rag = MedicationGraphRAG(env_path=".env")

raw_data = """
The patient is a 62-year-old man with a history of multiple chronic conditions
being managed through an extensive medication regimen.

He takes Lisinopril 10mg daily for hypertension.

He takes Metformin 500mg twice daily for diabetes.

He also takes Atorvastatin 40mg at bedtime for high cholesterol.

He takes Aspirin 81mg daily for heart disease prevention.
"""

query = "List all medications related to cardiovascular conditions and their dosages."

result = graph_rag.run_pipeline(
    raw_data,
    query,
    collection_name="medicationGraphRAGstore"
)

graph_rag.close()

test_case = LLMTestCase(
    input=query,
    actual_output=result["answer"],
    expected_output="""
The answer should list the cardiovascular medications and their dosages.
Expected medications:
- Aspirin 81mg
- Atorvastatin 40mg
""",
    retrieval_context=result["retrieval_context"]
)
ollama_model = OllamaModel(model="gemma3:latest")
answer_relevancy = AnswerRelevancyMetric(model=ollama_model)
faithfulness = FaithfulnessMetric(model=ollama_model)

evaluate(
    test_cases=[test_case],
    metrics=[answer_relevancy, faithfulness]
)