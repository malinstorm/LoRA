
# Fine-tuning av SmolLM2 med LoRA

## Hensikt

Hensikten med prosjektet er å teste hvordan en liten språkmodell kan tilpasses med LoRA.

- hvilke deler av modellen LoRA bør brukes på
- forskjellen mellom rank 8 og rank 16
- effekten av mer treningsdata
- effekten av å trene flere deler av modellen
- overfitting og early stopping
- om LoRA gjør modellen bedre på nye faglige spørsmål

## Avhengigheter

Prosjektet bruker:

- Python
- PyTorch
- Hugging Face Transformers
- PEFT
- NVIDIA GPU med CUDA

Basemodellen HuggingFaceTB/SmolLM2-135M-Instruct lastes fra Hugging Face Hub.

Opprett virtuelt miljø:

    python -m venv .venv

Aktiver miljøet i Windows:

    .venv\Scripts\activate

Oppgrader pip:

    python -m pip install --upgrade pip

Installer avhengighetene:

    pip install torch
    pip install transformers
    pip install peft

Eller samlet:

    pip install torch transformers peft

En enkel requirements.txt kan inneholde:

    torch
    transformers
    peft

Da kan avhengighetene installeres med:

    pip install -r requirements.txt

os og csv brukes også i enkelte scripts, men følger med Python og trenger ikke installeres med pip.

Scripts som bruker .to("cuda") krever PyTorch med CUDA-støtte og en kompatibel NVIDIA-GPU.

## Filer

**training_data.py**  
Det første og mindre treningssettet med 30 eksempler.

**training_data2.py**  
Et større treningssett som brukes i de senere eksperimentene.

**validation_data.py**  
Valideringssett med spørsmål som ikke finnes i treningsdataene. Brukes under treningen til å beregne validation loss og styre early stopping.

**test_data.py**  
Det opprinnelige mindre testsettet fra tidlige eksperimenter.

**test_data2.py**  
Det endelige testsettet med 25 spørsmål. Brukes til sammenligning av basemodellen og LoRA-modellene.

### Trening

**finetune_LoRA_qv_r8.py**  
LoRA på Q og V med rank 8.

**finetune_LoRA_qkvo_r8.py**  
LoRA på Q, K, V og O med rank 8.

**finetune_LoRA_qkvo_r16.py**  
LoRA på Q, K, V og O med rank 16.

**finetune_LoRA_qkvo_r16_training_set2.py**  
QKVO med rank 16 og det større treningssettet.

**finetune_LoRA_qkvo_mlp_r16_training_set2.py**  
LoRA på QKVO og MLP med rank 16 og det større treningssettet.

**finetune_LoRA_qkvo_mlp_r16_100epochs.py**  
QKVO + MLP med rank 16 og 100 epochs.

**finetune_LoRA_overfitting.py**  
Tidlig eksperiment for å undersøke overfitting.

### Evaluering

**test_base_model.py**  
Tester den originale SmolLM2-modellen uten LoRA på test_data2.py.

**test_models.py**  
Laster de lagrede LoRA-adapterne og tester dem på det samme testsettet. Resultatene lagres som CSV-filer.

### Andre eksperimenter

**model_experiment.py**  
Enkel utforsking av modellarkitektur, parametere og tekstgenerering.

**weight_experiment.py**  
Eksperiment med embedding-vekter og hvordan endringer i vektene påvirker modellen.

## SmolLM2

Basemodellen er HuggingFaceTB/SmolLM2-135M-Instruct.

SmolLM2 er en pretrained språkmodell med omtrent 135 millioner parametere. Den er allerede trent på tekst før dette prosjektet og kan derfor allerede språk og noe generell kunnskap.

Modellen genererer tekst ved å forutsi neste token basert på tokenene som allerede finnes i sekvensen.

Siden modellen er liten, har den også klare begrensninger i kunnskap og kvalitet på svarene.

## LoRA

LoRA står for Low-Rank Adaptation.

I stedet for å trene alle parameterne i modellen fryses basemodellen. Små trainable matriser legges til utvalgte deler av modellen.

Dette gjør det mulig å fine-tune modellen med mye færre trainable parameters.

Det minste oppsettet i prosjektet trente:

    460 800 / 134 975 808 = 0,3414 %

av parameterne.

## Q, K, V og O

Attention i en transformer bruker blant annet Q, K, V og O.

- Q - Query: hva et token leter etter
- K - Key: informasjon query sammenlignes med
- V - Value: informasjonen som faktisk hentes
- O - Output: projiserer resultatet fra attention videre i modellen

LoRA ble først testet på:

    q_proj + v_proj

Deretter:

    q_proj + k_proj + v_proj + o_proj

Målet var å se om det hjalp å la LoRA tilpasse flere deler av attention.

## MLP

LoRA ble så testet på MLP-delene:

- gate_proj
- up_proj
- down_proj

Det største oppsettet brukte derfor LoRA på:

    q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

Dette ga:

    4 884 480 / 139 399 488 = 3,5039 %

trainable parameters.

## Rank

LoRA rank bestemmer størrelsen på LoRA-matrisene.

    r = 8
    r = 16

Høyere rank gir flere trainable parameters og større kapasitet.

Det betyr ikke automatisk bedre resultater. Mer kapasitet kan også føre til mer overfitting.

lora_alpha ble holdt på 16.

## Training, validation og test

### Training data

Training data brukes til å oppdatere LoRA-parameterne.

Modellen gjør predictions, loss beregnes, gradients beregnes med backpropagation og optimizeren oppdaterer parameterne.

Svarene i treningsdataene følger formatet:

    DEFINITION:
    PURPOSE:
    EXAMPLE:

Prosjektet bruker både et mindre treningssett og et større treningssett for å undersøke effekten av mer treningsdata.

### Validation data

Validation data brukes under treningen, men brukes ikke til å oppdatere modellparameterne.

Etter hver epoch beregnes validation loss på et eget valideringssett. Det kjøres ikke backpropagation eller optimizer.step() på valideringsdataene.

Validation loss brukes til å følge med på hvordan modellen fungerer på data den ikke trener direkte på.

Hvis training loss fortsetter å gå ned samtidig som validation loss begynner å gå opp, er dette et tegn på overfitting.

Early stopping brukes for å stoppe treningen når validation loss ikke lenger forbedrer seg.

Modellen med lavest validation loss gjenopprettes før adapteren lagres.

Valideringssettet ble senere endret slik at spørsmålene ikke finnes i treningsdataene. Innlimt tekst

### Test data

Testdata brukes etter at treningen er ferdig.

Testdata påvirker ikke gradienter, parameteroppdateringer, validation loss eller early stopping.

Det endelige testsettet består av 25 spørsmål som ikke finnes som identiske treningsspørsmål.

Eksempler:

- confusion matrix
- precision
- recall
- F1 score
- cross-validation
- beam search
- top-k sampling
- top-p sampling
- positional encoding
- zero-shot learning

Basemodellen og LoRA-modellene evalueres på det samme test_data2.py.

## Treningsresultater

### QV, rank 8

Etter kjøring med det nye valideringssettet:

- Trainable parameters: 460 800
- Trainable: 0,3414 %
- Beste epoch: 83
- Beste validation loss: 1,8356

### Tidligere eksperimenter

De øvrige treningskjøringene ga:

**QKVO, rank 8**

- Trainable parameters: 921 600
- Trainable: ca. 0,68 %
- Beste epoch: 75
- Beste validation loss: 1,3769

**QKVO, rank 16**

- Trainable parameters: 1 843 200
- Trainable: 1,3517 %
- Beste epoch: 75
- Beste validation loss: 1,3743

**QKVO, rank 16, større treningssett**

- Trainable parameters: 1 843 200
- Trainable: 1,3517 %
- Beste epoch: 10
- Beste validation loss: 1,1659

**QKVO + MLP, rank 16, større treningssett**

- Trainable parameters: 4 884 480
- Trainable: 3,5039 %
- Beste epoch: 5
- Beste validation loss: 1,0446

Disse validation loss-verdiene kommer fra tidligere kjøringer og kan ikke sammenlignes direkte med QV-resultatet over fordi valideringssettet senere ble endret.

De opprinnelige eksperimentene viste at mer treningsdata ga lavere validation loss enn å bare øke rank eller legge LoRA på flere attention-projeksjoner.

Da LoRA også ble brukt på MLP-lagene, falt validation loss videre i disse kjøringene.

QKVO + MLP-modellen nådde beste validation loss ved epoch 5. Etter dette fortsatte training loss ned mens validation loss begynte å stige, som viste tegn på overfitting. Innlimt tekst

## Accuracy og loss

Dette er en tekstgenereringsoppgave, ikke en vanlig classification-oppgave.

Derfor finnes det ikke en vanlig accuracy under trening.

Treningen bruker loss som hovedmål.

Lavere loss betyr at modellen blir bedre til å forutsi riktige tokens i datasettet.

For å vurdere faglig kvalitet ble det brukt en enkel manuell score:

- 2 = faglig riktig
- 1 = delvis riktig
- 0 = feil eller manglende svar

Dette kalles manual factual score, ikke accuracy.

## Evaluering

Basemodellen og LoRA-modellene ble testet på de samme 25 spørsmålene.

Maks score var 50.

| Modell | Manual factual score | Prosent |
|---|---:|---:|
| SmolLM2 uten LoRA | 16/50 | 32 % |
| QV r8 | 22/50 | 44 % |
| QKVO r8 | 14/50 | 28 % |
| QKVO r16 | 16/50 | 32 % |
| QKVO r16, større treningssett | 18/50 | 36 % |
| QKVO + MLP r16, større treningssett | 19/50 | 38 % |
| QKVO + MLP r16, 100 epochs | 19/50 | 38 % |

Basemodellen kunne allerede svare riktig på noen ML-spørsmål, men ga også mange feil svar.

LoRA ga ikke en stabil forbedring i faglig kunnskap. QV r8 fikk høyest manual factual score med 44 %, mens de andre LoRA-oppsettene lå mellom 28 % og 38 %.

Større modeller eller flere trainable LoRA-parametere ga altså ikke automatisk bedre faglige svar.

Det tydeligste resultatet var svarformatet.

Alle de seks LoRA-modellene fulgte:

    DEFINITION:
    PURPOSE:
    EXAMPLE:

på alle 25 testspørsmålene.

Det gir 100 % format adherence for alle LoRA-modellene. test_models.py viste også gjennomsnittlig svarlengde mellom omtrent 56 og 60 genererte tokens. Innlimt tekst

## Kjøre evalueringen

Basemodellen testes med:

    python test_base_model.py

De lagrede LoRA-modellene testes med:

    python test_models.py

test_models.py lagrer resultatene i:

    results/evaluation_results.csv
    results/evaluation_summary.csv

## Konklusjon

LoRA gjorde det mulig å tilpasse SmolLM2 uten å trene hele modellen.

Modellen lærte først og fremst hvordan den skulle svare. Alle LoRA-modellene lærte formatet i treningsdataene og brukte det på alle de 25 usette testspørsmålene.

Den faglige kvaliteten forbedret seg derimot ikke stabilt. Basemodellen fikk 32 % manual factual score, mens LoRA-modellene lå mellom 28 % og 44 %.

Høyere rank, flere LoRA-lag og flere trainable parameters ga ikke automatisk bedre faglige svar.

LoRA fungerte derfor tydeligere som en metode for å tilpasse modellens responsformat og oppførsel enn som en metode for å tilføre ny kunnskap.

Hvis modellen skal bli mer kunnskapsrik, må den også trenes på den nye kunnskapen.