
import os
import csv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from test_data2 import test_data

# MODELL
base_model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"


# LAST TOKENIZER OG ORIGINAL BASE-MODELL
tokenizer = AutoTokenizer.from_pretrained(base_model_name)

model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.bfloat16
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

# TEST MODELLEN

results = []

print("\nTester original base-modell...\n")

for question in test_data:

    prompt = f"Question: {question}\nAnswer:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = output[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    has_definition = "DEFINITION:" in answer
    has_purpose = "PURPOSE:" in answer
    has_example = "EXAMPLE:" in answer

    complete_format = (
        has_definition
        and has_purpose
        and has_example
    )

    results.append({
        "model": "Base model",
        "adapter_path": "",
        "question": question,
        "answer": answer,
        "has_definition": has_definition,
        "has_purpose": has_purpose,
        "has_example": has_example,
        "complete_format": complete_format,
        "generated_tokens": len(generated_tokens)
    })

    print(f"QUESTION: {question}")
    print(answer)
    print("-" * 60)


# LAGRE RESULTATER
os.makedirs("results", exist_ok=True)

output_file = "results/base_model_results.csv"

fieldnames = [
    "model",
    "adapter_path",
    "question",
    "answer",
    "has_definition",
    "has_purpose",
    "has_example",
    "complete_format",
    "generated_tokens"
]

with open(output_file, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)

# OPPSUMMERING
complete_count = sum(
    result["complete_format"]
    for result in results
)

average_tokens = sum(
    result["generated_tokens"]
    for result in results
) / len(results)

print("\n" + "=" * 60)
print("BASE MODEL SUMMARY")
print("=" * 60)

print(f"Questions: {len(results)}")
print(
    f"Complete format: "
    f"{complete_count}/{len(results)} "
    f"({complete_count / len(results) * 100:.1f}%)"
)
print(f"Average generated tokens: {average_tokens:.2f}")

print(f"\nResultater lagret i: {output_file}")