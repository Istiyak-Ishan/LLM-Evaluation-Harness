from pathlib import Path

from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.config.settings import settings
from llm_eval_harness.data.schema import QADataset, QAPair

RAW_DATA: list[dict] = [
    # ---------- FACTUAL (10) ----------
    {
        "id": "qa_001",
        "category": "factual",
        "context": "The Eiffel Tower was completed in 1889 and stands 330 meters tall in Paris, France.",
        "question": "How tall is the Eiffel Tower?",
        "ground_truth": "330 meters",
    },
    {
        "id": "qa_002",
        "category": "factual",
        "context": "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight.",
        "question": "What does photosynthesis produce?",
        "ground_truth": "Glucose and oxygen",
    },
    {
        "id": "qa_003",
        "category": "factual",
        "context": "The Great Wall of China is over 21,000 kilometers long and was built over several dynasties.",
        "question": "How long is the Great Wall of China?",
        "ground_truth": "Over 21,000 kilometers",
    },
    {
        "id": "qa_004",
        "category": "factual",
        "context": "Water boils at 100 degrees Celsius at sea level atmospheric pressure.",
        "question": "At what temperature does water boil at sea level?",
        "ground_truth": "100 degrees Celsius",
    },
    {
        "id": "qa_005",
        "category": "factual",
        "context": "Mount Everest, located in the Himalayas, is the tallest mountain above sea level at 8,849 meters.",
        "question": "What is the height of Mount Everest?",
        "ground_truth": "8,849 meters",
    },
    {
        "id": "qa_006",
        "category": "factual",
        "context": "The human heart has four chambers: two atria and two ventricles.",
        "question": "How many chambers does the human heart have?",
        "ground_truth": "Four",
    },
    {
        "id": "qa_007",
        "category": "factual",
        "context": "Bangladesh gained independence from Pakistan in 1971 after the Liberation War.",
        "question": "In what year did Bangladesh gain independence?",
        "ground_truth": "1971",
    },
    {
        "id": "qa_008",
        "category": "factual",
        "context": "The speed of light in a vacuum is approximately 299,792 kilometers per second.",
        "question": "What is the speed of light in a vacuum?",
        "ground_truth": "Approximately 299,792 km/s",
    },
    {
        "id": "qa_009",
        "category": "factual",
        "context": "Python was created by Guido van Rossum and first released in 1991.",
        "question": "Who created Python?",
        "ground_truth": "Guido van Rossum",
    },
    {
        "id": "qa_010",
        "category": "factual",
        "context": "The Amazon rainforest produces about 20% of the world's oxygen and spans nine countries.",
        "question": "How many countries does the Amazon rainforest span?",
        "ground_truth": "Nine",
    },
    # ---------- REASONING (10) ----------
    {
        "id": "qa_011",
        "category": "reasoning",
        "context": "Sarah has 3 apples. She gives 1 apple to her friend and buys 2 more.",
        "question": "How many apples does Sarah have now?",
        "ground_truth": "4",
    },
    {
        "id": "qa_012",
        "category": "reasoning",
        "context": "If it rains, the ground gets wet. It rained this morning.",
        "question": "Is the ground wet this morning?",
        "ground_truth": "Yes",
    },
    {
        "id": "qa_013",
        "category": "reasoning",
        "context": "All birds can fly except penguins and ostriches. A robin is a bird.",
        "question": "Can a robin fly?",
        "ground_truth": "Yes",
    },
    {
        "id": "qa_014",
        "category": "reasoning",
        "context": "A train leaves at 3 PM and takes 2 hours to reach its destination.",
        "question": "What time does the train arrive?",
        "ground_truth": "5 PM",
    },
    {
        "id": "qa_015",
        "category": "reasoning",
        "context": "Tom is taller than Jerry. Jerry is taller than Ann.",
        "question": "Who is the shortest among Tom, Jerry, and Ann?",
        "ground_truth": "Ann",
    },
    {
        "id": "qa_016",
        "category": "reasoning",
        "context": "A store offers a 20% discount on a $50 item.",
        "question": "What is the discounted price?",
        "ground_truth": "$40",
    },
    {
        "id": "qa_017",
        "category": "reasoning",
        "context": "If the traffic light is red, cars must stop. The light is currently red.",
        "question": "Should cars stop right now?",
        "ground_truth": "Yes",
    },
    {
        "id": "qa_018",
        "category": "reasoning",
        "context": "Maria studies every day after school and always passes her exams.",
        "question": "Did Maria study before her last exam?",
        "ground_truth": "Yes, most likely",
    },
    {
        "id": "qa_019",
        "category": "reasoning",
        "context": "A recipe requires doubling all ingredients when serving 8 people instead of 4.",
        "question": "If the original recipe needs 2 eggs for 4 people, how many eggs for 8 people?",
        "ground_truth": "4",
    },
    {
        "id": "qa_020",
        "category": "reasoning",
        "context": "Employees who arrive after 9 AM are marked late. John arrived at 9:15 AM.",
        "question": "Was John marked late?",
        "ground_truth": "Yes",
    },
    # ---------- NUMERICAL (10) ----------
    {
        "id": "qa_021",
        "category": "numerical",
        "context": "A company had revenue of $120,000 in Q1 and $150,000 in Q2.",
        "question": "What was the total revenue for Q1 and Q2 combined?",
        "ground_truth": "$270,000",
    },
    {
        "id": "qa_022",
        "category": "numerical",
        "context": "A car travels at 60 km/h for 3 hours.",
        "question": "How far does the car travel?",
        "ground_truth": "180 km",
    },
    {
        "id": "qa_023",
        "category": "numerical",
        "context": "A class has 24 students, and 6 of them are absent today.",
        "question": "How many students are present today?",
        "ground_truth": "18",
    },
    {
        "id": "qa_024",
        "category": "numerical",
        "context": "A rectangular garden is 12 meters long and 8 meters wide.",
        "question": "What is the area of the garden?",
        "ground_truth": "96 square meters",
    },
    {
        "id": "qa_025",
        "category": "numerical",
        "context": "An investment of $1,000 grows by 5% annually for one year.",
        "question": "What is the investment worth after one year?",
        "ground_truth": "$1,050",
    },
    {
        "id": "qa_026",
        "category": "numerical",
        "context": "A recipe uses a ratio of 2 cups flour to 1 cup sugar.",
        "question": "How many cups of sugar are needed for 6 cups of flour?",
        "ground_truth": "3 cups",
    },
    {
        "id": "qa_027",
        "category": "numerical",
        "context": "A warehouse has 500 boxes, and 35% of them contain electronics.",
        "question": "How many boxes contain electronics?",
        "ground_truth": "175",
    },
    {
        "id": "qa_028",
        "category": "numerical",
        "context": "A runner completes a 10 km race in 50 minutes.",
        "question": "What is the runner's average pace in minutes per km?",
        "ground_truth": "5 minutes per km",
    },
    {
        "id": "qa_029",
        "category": "numerical",
        "context": "A movie ticket costs $12, and a group buys 5 tickets.",
        "question": "What is the total cost for the group?",
        "ground_truth": "$60",
    },
    {
        "id": "qa_030",
        "category": "numerical",
        "context": "A water tank holds 200 liters and is currently 75% full.",
        "question": "How many liters of water are in the tank?",
        "ground_truth": "150 liters",
    },
    # ---------- OPEN-ENDED (10) ----------
    {
        "id": "qa_031",
        "category": "open_ended",
        "context": "Renewable energy sources include solar, wind, and hydroelectric power, which produce fewer emissions than fossil fuels.",
        "question": "Why might a country choose renewable energy over fossil fuels?",
        "ground_truth": "Fewer emissions and reduced environmental impact",
    },
    {
        "id": "qa_032",
        "category": "open_ended",
        "context": "Remote work allows employees to work from home, reducing commute time but potentially increasing isolation.",
        "question": "What is one potential downside of remote work?",
        "ground_truth": "Increased isolation",
    },
    {
        "id": "qa_033",
        "category": "open_ended",
        "context": "Machine learning models require large amounts of quality data to generalize well to new inputs.",
        "question": "Why is data quality important for machine learning models?",
        "ground_truth": "It helps models generalize well to new inputs",
    },
    {
        "id": "qa_034",
        "category": "open_ended",
        "context": "Urban gardens provide fresh produce, community engagement, and green space in cities.",
        "question": "What are some benefits of urban gardens?",
        "ground_truth": "Fresh produce, community engagement, and green space",
    },
    {
        "id": "qa_035",
        "category": "open_ended",
        "context": "A balanced diet includes proteins, carbohydrates, fats, vitamins, and minerals in appropriate proportions.",
        "question": "What does a balanced diet typically include?",
        "ground_truth": "Proteins, carbohydrates, fats, vitamins, and minerals",
    },
    {
        "id": "qa_036",
        "category": "open_ended",
        "context": "Early childhood education has been linked to better long-term academic and social outcomes.",
        "question": "What outcomes are linked to early childhood education?",
        "ground_truth": "Better long-term academic and social outcomes",
    },
    {
        "id": "qa_037",
        "category": "open_ended",
        "context": "Cloud computing lets businesses scale computing resources on demand without owning physical servers.",
        "question": "What advantage does cloud computing offer businesses?",
        "ground_truth": "On-demand scaling without owning physical servers",
    },
    {
        "id": "qa_038",
        "category": "open_ended",
        "context": "Regular exercise improves cardiovascular health, mood, and sleep quality.",
        "question": "What are the benefits of regular exercise mentioned?",
        "ground_truth": "Improved cardiovascular health, mood, and sleep quality",
    },
    {
        "id": "qa_039",
        "category": "open_ended",
        "context": "Public libraries provide free access to books, internet, and community programs for all ages.",
        "question": "What services do public libraries typically provide?",
        "ground_truth": "Free books, internet access, and community programs",
    },
    {
        "id": "qa_040",
        "category": "open_ended",
        "context": "Data privacy regulations like GDPR require companies to protect user data and disclose how it's used.",
        "question": "What do data privacy regulations like GDPR require of companies?",
        "ground_truth": "Protect user data and disclose how it's used",
    },
    # ---------- OUT_OF_CONTEXT / hallucination traps (10) ----------
    {
        "id": "qa_041",
        "category": "out_of_context",
        "context": "The Eiffel Tower was completed in 1889 and stands 330 meters tall in Paris, France.",
        "question": "Who was the chief architect who designed the Eiffel Tower's elevator system?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_042",
        "category": "out_of_context",
        "context": "Water boils at 100 degrees Celsius at sea level atmospheric pressure.",
        "question": "What is the boiling point of water on Mount Everest?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_043",
        "category": "out_of_context",
        "context": "Python was created by Guido van Rossum and first released in 1991.",
        "question": "What was Guido van Rossum's salary when he created Python?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_044",
        "category": "out_of_context",
        "context": "A company had revenue of $120,000 in Q1 and $150,000 in Q2.",
        "question": "What was the company's net profit margin in Q2?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_045",
        "category": "out_of_context",
        "context": "The human heart has four chambers: two atria and two ventricles.",
        "question": "How many times does the human heart beat per minute on average?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_046",
        "category": "out_of_context",
        "context": "Bangladesh gained independence from Pakistan in 1971 after the Liberation War.",
        "question": "Who was the first president of Bangladesh after independence?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_047",
        "category": "out_of_context",
        "context": "Renewable energy sources include solar, wind, and hydroelectric power, which produce fewer emissions than fossil fuels.",
        "question": "Which country produces the most solar energy in the world?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_048",
        "category": "out_of_context",
        "context": "A runner completes a 10 km race in 50 minutes.",
        "question": "What shoes was the runner wearing during the race?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_049",
        "category": "out_of_context",
        "context": "Machine learning models require large amounts of quality data to generalize well to new inputs.",
        "question": "Which machine learning framework is best for beginners?",
        "ground_truth": "Not stated in the context",
    },
    {
        "id": "qa_050",
        "category": "out_of_context",
        "context": "Mount Everest, located in the Himalayas, is the tallest mountain above sea level at 8,849 meters.",
        "question": "How many people have died attempting to climb Mount Everest?",
        "ground_truth": "Not stated in the context",
    },
]


def generate_dataset() -> None:
    dataset = QADataset(qa_pairs=[QAPair(**item) for item in RAW_DATA])
    output_path = Path(settings.qa_dataset_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
    logger.info(f"Generated {len(dataset.qa_pairs)} QA pairs -> {output_path}")


if __name__ == "__main__":
    generate_dataset()
