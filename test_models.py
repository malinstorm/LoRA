# EVALUERING AV LAGREDE LORA-MODELLER

import csv
import os
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from test_data2 import test_data

# KONFIG
# Grunnmodellen som LoRA-adapterne er basert på.
model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"


# LoRA-adapterne som skal evalueres.
# Modellene er sortert etter økende kompleksitet.
models_to_test = [
    {
        "name": "QV r8",
        "path": "models/lora_qv_r8"
    },
    {
        "name": "QKVO r8",
        "path": "models/lora_qkvo_r8"
    },
    {
        "name": "QKVO r16",
        "path": "models/lora_qkvo_r16"
    },
    {
        "name": "QKVO r16 training set 2",
        "path": "models/lora_qkvo_r16_training_set2"
    },
    {
        "name": "QKVO + MLP r16 training set 2",
        "path": "models/lora_qkvo_mlp_r16_training_set2"
    },
    {
        "name": "QKVO + MLP r16 100 epochs",
        "path": "models/lora_qkvo_mlp_r16_100epochs"
    }
]


# TOKENIZER

# Laster tokenizeren.
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Bruker EOS-token som padding-token.
tokenizer.pad_token = tokenizer.eos_token


# RESULTATFILER

# Oppretter mappe for resultatene.
os.makedirs("results", exist_ok=True)

# Alle individuelle testsvar lagres her.
evaluation_results = []

# Oppsummering per modell lagres her.
summary_results = []


# EVALUERING

for model_info in models_to_test:

    model_name_short = model_info["name"]
    adapter_path = model_info["path"]

    print("\n")
    print("=" * 80)
    print(f"MODELL: {model_name_short}")
    print(f"ADAPTER: {adapter_path}")
    print("=" * 80)


    # LASTER MODELL
   

    # Laster en ny kopi av grunnmodellen.
    model = AutoModelForCausalLM.from_pretrained(
        model_name
    )

    # Laster LoRA-adapteren oppå grunnmodellen.
    model = PeftModel.from_pretrained(
        model,
        adapter_path
    )

    # Flytter modellen til NVIDIA-GPU.
    model = model.to("cuda")

    # Setter modellen i evalueringsmodus.
    model.eval()

    # DEKLARERING AV TELLERE
    
    number_of_questions = 0

    definition_count = 0
    purpose_count = 0
    example_count = 0
    complete_format_count = 0

    total_generated_tokens = 0


    # TESTSETT
 

    for question in test_data:

        # Lager prompten.
        test_prompt = (
            f"Question: {question}\n"
            f"Answer:\n"
        )


        # Tokeniserer prompten.
        test_inputs = tokenizer(
            test_prompt,
            return_tensors="pt"
        ).to("cuda")


        # Teller hvor mange tokens prompten inneholder.
        prompt_token_count = (
            test_inputs["input_ids"].shape[1]
        )


        # GENERERING
      
        # Genererer svar uten gradientberegning.
        with torch.no_grad():

            output = model.generate(
                **test_inputs,

                # Maksimalt antall nye tokens.
                max_new_tokens=80,

                # Stopper ved EOS-token.
                eos_token_id=tokenizer.eos_token_id,

                # Bruker EOS-token som padding.
                pad_token_id=tokenizer.eos_token_id
            )


        # Henter bare tokenene modellen genererte.
        generated_token_ids = (
            output[0][prompt_token_count:]
        )

        # Teller antall genererte tokens.
        generated_token_count = len(
            generated_token_ids
        )


        # Konverterer tokenene tilbake til tekst.
        generated_answer = tokenizer.decode(
            generated_token_ids,
            skip_special_tokens=True
        ).strip()


        # FORMATKONTROLL
       
        # Kontrollerer om forventede felter finnes.
        has_definition = (
            "DEFINITION:" in generated_answer
        )

        has_purpose = (
            "PURPOSE:" in generated_answer
        )

        has_example = (
            "EXAMPLE:" in generated_answer
        )


        # Komplett format krever alle tre feltene.
        complete_format = (
            has_definition
            and has_purpose
            and has_example
        )

        # OPPDATERER TELLERE
        

        number_of_questions += 1

        definition_count += int(
            has_definition
        )

        purpose_count += int(
            has_purpose
        )

        example_count += int(
            has_example
        )

        complete_format_count += int(
            complete_format
        )

        total_generated_tokens += (
            generated_token_count
        )


      
        # LAGRER RAW SCORE
        
        evaluation_results.append({
            "model": model_name_short,
            "adapter_path": adapter_path,
            "question": question,
            "answer": generated_answer,
            "has_definition": has_definition,
            "has_purpose": has_purpose,
            "has_example": has_example,
            "complete_format": complete_format,
            "generated_tokens": generated_token_count
        })


        # Skriver resultatet i terminalen.
        print(f"\nQuestion: {question}")
        print("Answer:")
        print(generated_answer)


    # BEREGNER RESULTATER FOR MODELLEN
   
    definition_rate = (
        definition_count
        / number_of_questions
        * 100
    )

    purpose_rate = (
        purpose_count
        / number_of_questions
        * 100
    )

    example_rate = (
        example_count
        / number_of_questions
        * 100
    )

    complete_format_rate = (
        complete_format_count
        / number_of_questions
        * 100
    )

    average_generated_tokens = (
        total_generated_tokens
        / number_of_questions
    )

    # LAGRER OPPSUMMERING
   
    summary_results.append({
        "model": model_name_short,
        "adapter_path": adapter_path,
        "questions": number_of_questions,
        "definition_count": definition_count,
        "purpose_count": purpose_count,
        "example_count": example_count,
        "complete_format_count": complete_format_count,
        "definition_rate_percent": round(
            definition_rate,
            2
        ),
        "purpose_rate_percent": round(
            purpose_rate,
            2
        ),
        "example_rate_percent": round(
            example_rate,
            2
        ),
        "complete_format_rate_percent": round(
            complete_format_rate,
            2
        ),
        "average_generated_tokens": round(
            average_generated_tokens,
            2
        )
    })


    # PRINTER OPPSUMMERING
   
    print("\n")
    print("-" * 80)
    print(f"OPPSUMMERING: {model_name_short}")
    print("-" * 80)

    print(
        f"DEFINITION: "
        f"{definition_count}/{number_of_questions} "
        f"({definition_rate:.1f}%)"
    )

    print(
        f"PURPOSE: "
        f"{purpose_count}/{number_of_questions} "
        f"({purpose_rate:.1f}%)"
    )

    print(
        f"EXAMPLE: "
        f"{example_count}/{number_of_questions} "
        f"({example_rate:.1f}%)"
    )

    print(
        f"Komplett format: "
        f"{complete_format_count}/{number_of_questions} "
        f"({complete_format_rate:.1f}%)"
    )

    print(
        f"Gjennomsnittlig antall genererte tokens: "
        f"{average_generated_tokens:.1f}"
    )


    # FRIGJØR GPU-MINNE
    
    # Fjerner modellen før neste adapter lastes.
    del model

    # Frigjør ubrukt CUDA-minne.
    torch.cuda.empty_cache()


# LAGRER ALLE TESTSVAR

detailed_results_path = (
    "results/evaluation_results.csv"
)

with open(
    detailed_results_path,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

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

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        evaluation_results
    )


# LAGRER OPPSUMMERING


summary_results_path = (
    "results/evaluation_summary.csv"
)

with open(
    summary_results_path,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    fieldnames = [
        "model",
        "adapter_path",
        "questions",
        "definition_count",
        "purpose_count",
        "example_count",
        "complete_format_count",
        "definition_rate_percent",
        "purpose_rate_percent",
        "example_rate_percent",
        "complete_format_rate_percent",
        "average_generated_tokens"
    ]

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        summary_results
    )


# SAMLET RESULTATTABELL


print("\n")
print("=" * 80)
print("SAMLET RESULTAT")
print("=" * 80)

for result in summary_results:

    print(
        f"{result['model']}: "
        f"komplett format = "
        f"{result['complete_format_rate_percent']}% | "
        f"gjennomsnitt tokens = "
        f"{result['average_generated_tokens']}"
    )


# PRINT AV RESULTATER


print("\n")
print("=" * 80)
print("EVALUERING FERDIG")
print("=" * 80)

print(
    f"\nAlle testsvar er lagret i: "
    f"{detailed_results_path}"
)

print(
    f"Oppsummeringen er lagret i: "
    f"{summary_results_path}"
)