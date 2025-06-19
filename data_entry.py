import json

# Load master and prediction files
with open("forecasting_qa_news.json", "r", encoding="utf-8") as f:
    master_data = json.load(f)

with open("Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json", "r", encoding="utf-8") as f:
    predictions_data = json.load(f)

# Build a lookup dictionary for quick access: question_text -> answer
master_lookup = {entry["question"]: entry["answer"] for entry in master_data}

# Update predictions with ground truth where available
updated_predictions = []
for entry in predictions_data:
    question = entry.get("question")
    if question in master_lookup:
        if "ground_truth" not in entry:
            entry["ground_truth"] = master_lookup[question]
    updated_predictions.append(entry)

# Save updated predictions
with open("Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json", "w", encoding="utf-8") as f:
    json.dump(updated_predictions, f, indent=4, ensure_ascii=False)

print("✅ Updated prediction file saved as 'Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json'")
