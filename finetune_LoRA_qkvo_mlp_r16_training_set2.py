
# LoRA = Low-Rank Adaptation.
# En metode for å finjustere en modell uten å trene alle de originale vektene.

# from training_data import training_data
from training_data2 import training_data
from validation_data import validation_data
from test_data2 import test_data

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# PEFT = Parameter-Efficient Fine-Tuning.
# En samling metoder for å tilpasse en modell uten å trene alle parameterne.
from peft import LoraConfig, get_peft_model


# MODELL OG TOKENIZER

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

# Laster tokenizeren.
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Bruker EOS-token som padding-token.
tokenizer.pad_token = tokenizer.eos_token

# Laster den ferdigtrente grunnmodellen.
model = AutoModelForCausalLM.from_pretrained(model_name)

# Flytter modellen til NVIDIA-GPU.
model = model.to("cuda")


# LORA

# Konfigurerer LoRA-adapterne.
lora_config = LoraConfig(
    r=16,  # økte fra 8
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Kobler LoRA-adapterne til grunnmodellen.
model = get_peft_model(model, lora_config)

model.print_trainable_parameters()


# TRENINGSDATA

training_texts = []

for train in training_data:
    text = (
        f"Question: {train['question']}\n"
        f"Answer:\n{train['answer']}"
        f"{tokenizer.eos_token}"
    )

    training_texts.append(text)


# Tokeniserer treningsdataene.
train_inputs = tokenizer(
    training_texts,
    return_tensors="pt",
    padding=True,
    truncation=True
)

# Beholder treningsdataene på CPU.
# Bare hver mini-batch flyttes til GPU under treningen.
train_input_ids = train_inputs["input_ids"]
train_attention_mask = train_inputs["attention_mask"]

# Lager labels som modellen skal lære å predikere.
train_labels = train_input_ids.clone()

# Padding skal ikke bidra til loss.
train_labels[train_attention_mask == 0] = -100


# VALIDERINGSDATA

validation_texts = []

for validation in validation_data:
    text = (
        f"Question: {validation['question']}\n"
        f"Answer:\n{validation['answer']}"
        f"{tokenizer.eos_token}"
    )

    validation_texts.append(text)


# Tokeniserer valideringsdataene.
validation_inputs = tokenizer(
    validation_texts,
    return_tensors="pt",
    padding=True,
    truncation=True
)

# Beholder valideringsdataene på CPU.
validation_input_ids = validation_inputs["input_ids"]
validation_attention_mask = validation_inputs["attention_mask"]

# Lager labels for valideringen.
validation_labels = validation_input_ids.clone()

# Padding skal ikke bidra til validation loss.
validation_labels[validation_attention_mask == 0] = -100


# OPTIMIZER


# AdamW oppdaterer bare parameterne som er trenbare.
optimizer = torch.optim.AdamW(
    filter(lambda parameter: parameter.requires_grad, model.parameters()),
    lr=2e-4
)

# MINI-BATCH

batch_size = 4

# EARLY STOPPING


best_validation_loss = float("inf")
best_model_state = None


no_epochs_stop = 10
epochs_no_improvement = 0
best_epoch = 0


# TRENING OG VALIDERING


for epoch in range(300):

    # Setter modellen i treningsmodus.
    model.train()

    total_train_loss = 0
    number_of_batches = 0


    # TRENING MED MINI-BATCHES


    for start in range(0, train_input_ids.size(0), batch_size):

        end = start + batch_size

        # Henter én liten batch og flytter den til GPU.
        batch_input_ids = train_input_ids[start:end].to("cuda")
        batch_attention_mask = train_attention_mask[start:end].to("cuda")
        batch_labels = train_labels[start:end].to("cuda")

        # Nullstiller gradientene før denne batchen.
        optimizer.zero_grad()

        # Forward pass på denne batchen.
        train_outputs = model(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_mask,
            labels=batch_labels
        )

        # Henter loss for denne batchen.
        loss = train_outputs.loss

        # Beregner gradientene.
        loss.backward()

        # Oppdaterer LoRA-parameterne.
        optimizer.step()

        total_train_loss += loss.item()

        number_of_batches += 1


    # Gjennomsnittlig training loss for hele epochen.
    train_loss = total_train_loss / number_of_batches


    # VALIDERING
  

    # Setter modellen i evalueringsmodus.
    model.eval()


    total_validation_loss = 0
    number_of_validation_batches = 0


    # Validering uten gradientberegning.
    with torch.no_grad():

        for start in range(
            0,
            validation_input_ids.size(0),
            batch_size
        ):

            end = start + batch_size

            # Henter én validation-batch og flytter den til GPU.
            batch_validation_input_ids = (
                validation_input_ids[start:end].to("cuda")
            )

            batch_validation_attention_mask = (
                validation_attention_mask[start:end].to("cuda")
            )

            batch_validation_labels = (
                validation_labels[start:end].to("cuda")
            )

            # Forward pass på validation-batchen.
            validation_outputs = model(
                input_ids=batch_validation_input_ids,
                attention_mask=batch_validation_attention_mask,
                labels=batch_validation_labels
            )

            total_validation_loss += validation_outputs.loss.item()
            number_of_validation_batches += 1


    # Gjennomsnittlig validation loss.
    validation_loss = (
        total_validation_loss / number_of_validation_batches
    )

    # EARLY STOPPING
    

    # Sjekker om validation loss er bedre enn tidligere.
    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        best_epoch = epoch + 1

        # Lagrer en kopi av den beste modellen.
        best_model_state = {
            name: parameter.detach().clone()
            for name, parameter in model.state_dict().items()
        }

        # Nullstiller early-stopping-telleren.
        epochs_no_improvement = 0

    else:

        # Ingen forbedring denne epochen.
        epochs_no_improvement += 1


    # Skriver ut resultatet.
    print(
        f"Epoch {epoch + 1}: "
        f"train loss = {train_loss:.4f} | "
        f"validation loss = {validation_loss:.4f}"
    )


    if epochs_no_improvement >= no_epochs_stop:

        print(f"\nEarly stopping at epoch {epoch + 1}")

        break

# GJENOPPRETTER BESTE MODELL


# Går tilbake til modellen med lavest validation loss.
model.load_state_dict(best_model_state)

print(f"\nBest epoch: {best_epoch}")
print(f"Best validation loss: {best_validation_loss:.4f}")


# LAGRER DEN BESTE LORA-MODELLEN

# Lagrer LoRA-adapteren.
model.save_pretrained(
    "models/lora_qkvo_mlp_r16_training_set2"
)

# Lagrer tokenizeren sammen med modellen.
tokenizer.save_pretrained(
    "models/lora_qkvo_mlp_r16_training_set2"
)
print(
    "\nModellen er lagret i "
    "models/lora_qkvo_mlp_r16_training_set2"
)


# TEST


# Setter modellen i evalueringsmodus.
model.eval()

print("\nTEST RESULTS")

for question in test_data:

    # Lager prompten.
    test_prompt = (
        f"Question: {question}\n"
        f"Answer:\n"
    )

    # Tokeniserer testspørsmålet.
    test_inputs = tokenizer(
        test_prompt,
        return_tensors="pt"
    ).to("cuda")


    # Genererer svar uten gradientberegning.
    with torch.no_grad():

        output = model.generate(
            **test_inputs,

            # Maksimalt antall nye tokens modellen får generere.
            max_new_tokens=80,

            # Stopper genereringen når modellen produserer EOS-tokenet.
            eos_token_id=tokenizer.eos_token_id,

            # Bruker samme token til padding.
            pad_token_id=tokenizer.eos_token_id
        )


    # Gjør tokenene tilbake til lesbar tekst.
    result = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )


    # Skriver ut resultatet.
    print("\n" + result)