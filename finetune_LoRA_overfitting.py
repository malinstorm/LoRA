# LoRA = Low-Rank Adaptation.
# En metode for å finjustere en modell uten å trene alle de originale vektene.

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# PEFT = Parameter-Efficient Fine-Tuning.
# En samling metoder for å tilpasse en stor modell uten å trene alle parameterne.
from peft import LoraConfig, get_peft_model

# Modellen som skal finjusteres
model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

# Laster tokenizeren
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Laster den ferdigtrente grunnmodellen
model = AutoModelForCausalLM.from_pretrained(model_name)

# Flytter modellen til NVIDIA-GPU
model = model.to("cuda")

# Konfigurerer LoRA-adapterne
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05, # Dropout introduserer kontrollert tilfeldighet ved at 
    # ulike forbindelser/aktiveringer droppes tilfeldig fra steg til steg.
    bias="none",
    task_type="CAUSAL_LM"
)

# Kobler LoRA-adapterne til grunnmodellen
model = get_peft_model(model, lora_config)

# Viser hvor mange parametere som faktisk skal trenes
model.print_trainable_parameters()


# Treningsdata for modelltilpasningen.
# Modellen skal lære å svare med en fast struktur:
# DEFINITION, PURPOSE og EXAMPLE.

training_data = [
    {
        "question": "What is RAG?",
        "answer": """DEFINITION: RAG combines a language model with information retrieved from external sources.
        PURPOSE: Give the model access to relevant information when generating a response.
        EXAMPLE: A chatbot retrieves relevant sections from an organization's documents before answering a question."""
    },
    {
        "question": "What is fine-tuning?",
        "answer": """DEFINITION: Fine-tuning is additional training of a pretrained model on a specialized dataset.
        PURPOSE: Adapt the model to a specific task, domain, or desired behavior.
        EXAMPLE: A language model can be fine-tuned to consistently respond using a specific format."""
    },
    {
        "question": "What is a language model?",
        "answer": """DEFINITION: A language model learns statistical patterns in language and predicts tokens based on context.
        PURPOSE: Process and generate text based on patterns learned during training.
        EXAMPLE: A language model can generate a continuation of a sentence based on the preceding text."""
    },
    {
        "question": "What is machine learning?",
        "answer": """DEFINITION: Machine learning uses algorithms that learn patterns from data.
        PURPOSE: Make predictions or perform tasks without explicitly programming every rule.
        EXAMPLE: A classification model can learn from labeled emails to classify new messages as spam or not spam."""
    }
]

training_texts = []

# Går gjennom hvert eksempel i treningssettet.
for train in training_data:

    # Setter sammen spørsmål og ønsket svar til én tekst.
    text = (
        f"Question: {train['question']}\n"
        f"Answer:\n{train['answer']}"
    )

    # Legger den ferdige teksten til i listen.
    training_texts.append(text)


# Bruker modellens end-of-sequence-token (EOS)
# som padding-token.
tokenizer.pad_token = tokenizer.eos_token


# Tokeniserer alle treningstekstene.
# Teksten konverteres til token-ID-er som modellen kan behandle.
inputs = tokenizer(
    training_texts,

    # Returnerer resultatet som PyTorch-tensorer.
    return_tensors="pt",

    # Fyller korte eksempler med padding slik at alle får samme lengde.
    padding=True,

    # Kutter teksten dersom den overstiger modellens maksimale lengde.
    truncation=True
)

# Flytter tokenene til GPU-en.
input_ids = inputs["input_ids"].to("cuda")
attention_mask = inputs["attention_mask"].to("cuda")

# Labels er fasiten modellen skal lære å predikere.
# Samme tokens brukes som input, fordi en causal language model
# Predikerer neste token i sekvensen.
labels = input_ids.clone()

# Lager optimizer.
# Optimizer bruker gradientene til å oppdatere LoRA-parameterne.
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-4
)

# Setter modellen i treningsmodus.
model.train()

# Trener i 20 epoker.
for epoch in range(160):

    # initialiserer gradienter til 0
    optimizer.zero_grad()

    # Forward pass: modellen beregner prediksjoner og loss.
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels
    )

    loss = outputs.loss

    # Backpropagation: beregner gradientene.
    loss.backward()

    # Oppdaterer de trenbare LoRA-parameterne.
    optimizer.step()

    print(f"Epoch {epoch + 1}: loss = {loss.item():.4f}")


    # Setter modellen i evalueringsmod
model.eval()

test_prompt = """Question: What is tokenization?
Answer:
"""

# Konverterer test_prompt til tokens og flytter dem til GPU.
test_inputs = tokenizer(
    test_prompt,
    return_tensors="pt"
).to("cuda")

# Genererer svar uten gradientberegning
with torch.no_grad():
    output = model.generate(
        **test_inputs,
        max_new_tokens=80
    )

# dekoder tokens
result = tokenizer.decode(
    output[0],
    skip_special_tokens=True
)

print("\nLoRA model response:")
print(result)

"""
finetune_lora_overfitting.py
- lite datasett
- training loss: 3.97 --> ~0.13
- dårligere generalisering
- demonstrerer overfitting """