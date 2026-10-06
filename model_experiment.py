# Importerer PyTorch.
# PyTorch brukes til tensorer, modellvekter og beregninger på CPU/GPU.
import torch

# Importerer to komponenter fra Hugging Face Transformers:
# AutoTokenizer konverterer tekst til tokens som modellen forstår.
# AutoModelForCausalLM laster en språkmodell som predikerer neste token.
from transformers import AutoTokenizer, AutoModelForCausalLM


# Angir hvilken eksisterende modell fra Hugging Face som skal brukes.
# SmolLM2-135M-Instruct har omtrent 135 millioner parametere.
model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"


# Laster tokenizeren som hører til modellen.
# Den konverterer vanlig tekst til numeriske token-ID-er.
tokenizer = AutoTokenizer.from_pretrained(model_name)


# Laster modellarkitekturen og de ferdigtrente modellvektene.
model = AutoModelForCausalLM.from_pretrained(model_name)

# Flytter modellen og alle modellvektene til NVIDIA-GPU-en.
# "cuda" er PyTorch-grensesnittet mot NVIDIA-GPU.
model = model.to("cuda")


# Skriver ut modellens arkitektur.
# Dette viser blant annet transformer-lag, attention-lag og MLP-lag.
print(model)


# Går gjennom modellens parametere (de lærte vektene).
# name inneholder navnet på parameteren.
# parameter inneholder selve PyTorch-tensoren med vektene.
for name, parameter in model.named_parameters():

    print(name, parameter.shape)

    # Stopper etter den første parameter
    break

# Teksten vi sender inn til modellen
prompt = "What is a fish"

# Gjør teksten om til tokens og flytter dem til GPU
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

# Lar modellen generere flere tokens
with torch.no_grad(): # ikke noen beregninger/gradienter
    outputs = model.generate(
        **inputs,
        max_new_tokens=30
    )

# Gjør token-ID-ene tilbake til lesbar tekst
result = tokenizer.decode(outputs[0], skip_special_tokens=True)

# Skriver resultatet
print("\nModellens svar:")
print(result)