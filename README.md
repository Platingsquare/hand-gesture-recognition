# Egna handgester

En portabel prototyp för att känna igen handgester som användaren själv spelar in. Appen använder en utbytbar bildmodell från Hugging Face för att skapa bildrepresentationer och jämför tidssekvenser från kameran med sparade exempel. Ingen ASL- eller annan teckenspråksmodell används.

## Krav

- Python 3.10 eller senare
- En webbläsare med tillgång till kamera
- Internet vid första körningen för att hämta Hugging Face-modellen

CPU fungerar, men GPU rekommenderas för snabbare igenkänning. Modellen laddas först när den första kamerabilden behandlas.

## Installation

Skapa och aktivera en virtuell miljö:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

På macOS/Linux används i stället:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Installera beroenden:

```bash
python -m pip install -r requirements.txt
```

Om installation av PyTorch misslyckas, följ PyTorchs installationsväljare för din plattform och installera sedan de övriga paketen från `requirements.txt`.

## Kör

```bash
python main.py
```

Öppna adressen som Gradio skriver ut, tillåt kameran och:

1. Skriv ett namn på gesten.
2. Tryck **Börja spela in** och gör gesten framför kameran.
3. Tryck **Avsluta & spara gest** efter minst en kamerabildruta.
4. Upprepa gärna inspelningen flera gånger för samma gest. Variera hastighet och avstånd lite.

Igenkänningen visas i etiketten högst upp. **Matchningskänslighet** styr hur lika en gest måste vara sin inspelade referens; lägre värde är striktare. Kameran behöver fortsätta strömma för att liveigenkänningen ska uppdateras.

Inspelningar sparas som embedding-sekvenser i `recordings/`, separat per modell. Originalvideo sparas inte.

## Byta Hugging Face-modell

Standardmodellen anges i `config.json`. Du kan använda en annan kompatibel Hugging Face-visionmodell utan att ändra applikationskoden genom att ändra `model_id`, eller ange miljövariabeln `HF_MODEL_ID`:

```powershell
$env:HF_MODEL_ID = "facebook/dinov2-small"
python main.py
```

Modellen ska kunna laddas med `transformers.AutoImageProcessor` och `transformers.AutoModel`, och ge `pooler_output` eller `last_hidden_state`. Varje modell får en egen inspelningsfil; spela in referenser på nytt när du byter modell eftersom vektorer från olika modeller inte kan jämföras.

## Tester

```bash
python -m unittest discover -s tests -v
```

## Kända begränsningar

- Prototypen använder hela kamerabilden, inte handlandmärken. Bakgrund, ljus, avstånd och kameravinkel kan därför påverka igenkänningen.
- Matchning mot inspelade exempel är inte samma sak som att träna om en modell. Den lär sig endast de sekvenser som sparats och kan blanda ihop liknande rörelser.
- Resultatet beror på vald Hugging Face-modell. En modell med generella bildrepresentationer är inte nödvändigtvis optimerad för handgester.
- Liveklassificering körs ungefär fyra gånger per sekund; CPU-inferens kan vara långsam, särskilt första gången när modellen laddas.
- Det finns ännu inget gränssnitt för att ta bort en felaktig inspelning eller exportera/importera datamängder.
- Kameratillstånd hanteras av webbläsaren. Vid åtkomst från en annan dator kräver många webbläsare HTTPS.
