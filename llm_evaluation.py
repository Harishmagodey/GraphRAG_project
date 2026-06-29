import textwrap
from graph_rag import MedicationGraphRAG
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import OllamaModel
from deepeval import evaluate
graph_rag = MedicationGraphRAG(env_path=".env")
raw_data = textwrap.dedent("""
    The patient is a 62-year-old man with a history of multiple chronic conditions
    being managed through an extensive medication regimen. He was prescribed
    Lisinopril, Metformin, Atorvastatin, Aspirin, Levothyroxine, and Sertraline
    over the course of the past year, with his treatment plan adjusted several
    times based on follow-up visits.
    
    He takes Lisinopril 10mg daily for hypertension, but often misses his
    Metformin 500mg dose which should be taken twice daily for diabetes. His
    cardiologist also started him on Atorvastatin 40mg at bedtime for high
    cholesterol after his last lipid panel showed elevated LDL levels. To reduce
    his risk of cardiovascular events, he was additionally prescribed Aspirin
    81mg daily for heart disease prevention, which he takes alongside his
    breakfast each morning.
    
    Following a routine thyroid screening, he was found to have an underactive
    thyroid and was started on Levothyroxine 75mcg every morning for
    hypothyroidism, to be taken on an empty stomach before any other medications.
    More recently, after reporting persistent low mood and difficulty sleeping
    during a wellness visit, his primary care physician added Sertraline 50mg
    daily for depression, with plans to reassess the dosage after eight weeks.
    
    Despite the number of prescriptions, the patient has had difficulty
    maintaining consistency with his Metformin and occasionally forgets his
    evening Atorvastatin dose, which his care team is now addressing through a
    simplified pill organizer and reminder system.
    """).strip()
query = "Which medication is prescribed for diabetes?"
result = graph_rag.run_pipeline(
    raw_data,
    query,
    collection_name="medicationGraphRAGStore"
)

graph_rag.close()
test_case = LLMTestCase(
    input=query,
    actual_output=result["answer"],
    expected_output="""
The answer should mention Metformin 500mg twice daily for diabetes.
""",
    retrieval_context=result["retrieval_context"]
    [:5]
)
ollama_model = OllamaModel(model="gemma3:latest")

answer_relevancy = AnswerRelevancyMetric(model=ollama_model)
faithfulness = FaithfulnessMetric(model=ollama_model)
evaluate(
    test_cases=[test_case],
    metrics=[answer_relevancy, faithfulness]
)