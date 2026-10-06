# LoRA = Low-Rank Adaptation.
# En metode for å finjustere en modell uten å trene alle de originale vektene.

from training_data2 import training_data
from validation_data import validation_data
from test_data2 import test_data

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


# Modell og tokenizer

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)
model = model.to("cuda")


# LoRA-konfigurasjon

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# Treningsdata

training_texts = []

for train in training_data:
    text = (
        f"Question: {train['question']}\n"
        f"Answer:\n{train['answer']}"
        f"{tokenizer.eos_token}"
    )

    training_texts.append(text)

train_inputs = tokenizer(
    training_texts,
    return_tensors="pt",
    padding=True,
    truncation=True
)

# Datasettet ligger på CPU. Hver batch flyttes til GPU under trening.
train_input_ids = train_inputs["input_ids"]
train_attention_mask = train_inputs["attention_mask"]

train_labels = train_input_ids.clone()

# Padding ignoreres i loss.
train_labels[train_attention_mask == 0] = -100


# Valideringsdata

validation_texts = []

for validation in validation_data:
    text = (
        f"Question: {validation['question']}\n"
        f"Answer:\n{validation['answer']}"
        f"{tokenizer.eos_token}"
    )

    validation_texts.append(text)

validation_inputs = tokenizer(
    validation_texts,
    return_tensors="pt",
    padding=True,
    truncation=True
)

validation_input_ids = validation_inputs["input_ids"]
validation_attention_mask = validation_inputs["attention_mask"]

validation_labels = validation_input_ids.clone()

# Padding ignoreres i validation loss.
validation_labels[validation_attention_mask == 0] = -100


# Optimizer

optimizer = torch.optim.AdamW(
    filter(lambda parameter: parameter.requires_grad, model.parameters()),
    lr=2e-4
)


# Mini-batch

batch_size = 4


# Early stopping

best_validation_loss = float("inf")
best_model_state = None
patience = 10
epochs_without_improvement = 0
best_epoch = 0


# Trening og validering

for epoch in range(300):

    model.train()

    total_train_loss = 0
    number_of_batches = 0

    for start in range(0, train_input_ids.size(0), batch_size):

        end = start + batch_size

        batch_input_ids = train_input_ids[start:end].to("cuda")
        batch_attention_mask = train_attention_mask[start:end].to("cuda")
        batch_labels = train_labels[start:end].to("cuda")

        optimizer.zero_grad()

        train_outputs = model(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_mask,
            labels=batch_labels
        )

        loss = train_outputs.loss

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()
        number_of_batches += 1

    train_loss = total_train_loss / number_of_batches

    model.eval()

    total_validation_loss = 0
    number_of_validation_batches = 0

    with torch.no_grad():

        for start in range(
            0,
            validation_input_ids.size(0),
            batch_size
        ):

            end = start + batch_size

            batch_validation_input_ids = (
                validation_input_ids[start:end].to("cuda")
            )

            batch_validation_attention_mask = (
                validation_attention_mask[start:end].to("cuda")
            )

            batch_validation_labels = (
                validation_labels[start:end].to("cuda")
            )

            validation_outputs = model(
                input_ids=batch_validation_input_ids,
                attention_mask=batch_validation_attention_mask,
                labels=batch_validation_labels
            )

            total_validation_loss += validation_outputs.loss.item()
            number_of_validation_batches += 1

    validation_loss = (
        total_validation_loss / number_of_validation_batches
    )

    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss
        best_epoch = epoch + 1

        best_model_state = {
            name: parameter.detach().clone()
            for name, parameter in model.state_dict().items()
        }

        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    print(
        f"Epoch {epoch + 1}: "
        f"train loss = {train_loss:.4f} | "
        f"validation loss = {validation_loss:.4f}"
    )

    if epochs_without_improvement >= patience:
        print(f"\nEarly stopping at epoch {epoch + 1}")
        break


# Gjenoppretter modellen med lavest validation loss.

model.load_state_dict(best_model_state)

print(f"\nBest epoch: {best_epoch}")
print(f"Best validation loss: {best_validation_loss:.4f}")


# Lagrer LoRA-adapter og tokenizer.

model.save_pretrained(
    "models/lora_qkvo_r16_training_set2"
)

tokenizer.save_pretrained(
    "models/lora_qkvo_r16_training_set2"
)

print(
    "\nModellen er lagret i "
    "models/lora_qkvo_r16_training_set2"
)


# Test

model.eval()

print("\nTEST RESULTS")

for question in test_data:

    test_prompt = (
        f"Question: {question}\n"
        f"Answer:\n"
    )

    test_inputs = tokenizer(
        test_prompt,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():

        output = model.generate(
            **test_inputs,
            max_new_tokens=80,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    result = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    print("\n" + result)