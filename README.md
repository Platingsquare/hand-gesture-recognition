# Egna handgester

En portabel prototyp för att känna igen handgester som du själv spelar in. Appen använder en utbytbar bildmodell från Hugging Face och jämför kamerabilden med sparade gest-exempel. Det här är **inte** en ASL- eller teckenspråksklassificerare.

Följ guiden från början om du inte har installerat eller kört projektet tidigare.

## Innehåll

1. [Krav](#krav)
2. [Hämta och öppna projektet](#1-hämta-och-öppna-projektet)
3. [Installera Python](#2-installera-python)
4. [Skapa en virtuell miljö](#3-skapa-en-virtuell-miljö)
5. [Installera projektets paket](#4-installera-projektets-paket)
6. [Starta appen](#5-starta-appen)
7. [Spela in och känna igen en gest](#6-spela-in-och-känna-igen-en-gest)
8. [Byta Hugging Face-modell](#byta-hugging-face-modell)
9. [Köra tester](#köra-tester)
10. [Felsökning](#felsökning)
11. [Begränsningar](#begränsningar)

## Krav

- Python 3.10 eller senare.
- En webbläsare med tillgång till kamera, till exempel Chrome, Edge eller Firefox.
- Internet vid första körningen för att ladda ner AI-modellen från Hugging Face.
- Tillräckligt med ledigt diskutrymme för Python-paketen och modellen.

Appen fungerar med CPU, men en GPU kan göra igenkänningen snabbare. Modellen hämtas första gången kameran skickar en bild till appen, så uppstarten kan då ta en stund.

## 1. Hämta och öppna projektet

Öppna projektmappen i VS Code. Kontrollera att mappen innehåller bland annat `main.py`, `requirements.txt` och `config.json`.

Öppna sedan en terminal i projektmappen:

- **VS Code:** välj **Terminal → New Terminal**.
- Kontrollera att terminalens aktuella mapp är projektmappen innan du kör kommandona nedan.

Om projektet inte redan finns på datorn hämtar du det från den plats där projektet har delats ut och öppnar den hämtade mappen i VS Code.

## 2. Installera Python

Kontrollera om Python redan finns installerat:

**Windows PowerShell:**

```powershell
py --version
```

**macOS eller Linux:**

```bash
python3 --version
```

Om kommandot inte fungerar installerar du Python 3.10 eller senare och öppnar en ny terminal. På Windows kan du installera Python från [python.org](https://www.python.org/downloads/). På macOS/Linux använder du en Python-installation som passar din distribution.

## 3. Skapa en virtuell miljö

En virtuell miljö håller projektets Python-paket separerade från andra projekt på datorn. Kör kommandot som passar ditt operativsystem **i projektmappen**.

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Om PowerShell blockerar aktiveringen kan du i stället öppna **Kommandotolken (cmd)** och köra:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

**macOS eller Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

När miljön är aktiverad brukar terminalprompten börja med `(.venv)`. Om du öppnar en ny terminal senare behöver du aktivera miljön igen innan du installerar paket, startar appen eller kör tester.

## 4. Installera projektets paket

Med den virtuella miljön aktiverad kör du:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Installationen kan ta några minuter, särskilt eftersom PyTorch är ett stort paket. Om PyTorch-installationen misslyckas följer du PyTorchs officiella installationsväljare för din plattform och installerar därefter resten av paketen från `requirements.txt`.

## 5. Starta appen

I den aktiverade virtuella miljön, från projektmappen:

```bash
python main.py
```

Första gången kan det dröja medan AI-modellen laddas ner. När Gradio startat visar terminalen en lokal webbadress, vanligtvis `http://127.0.0.1:7860`. Öppna adressen i webbläsaren.

Låt terminalen vara öppen medan du använder appen. För att stänga appen går du tillbaka till terminalen och trycker **Ctrl+C**.

## 6. Spela in och känna igen en gest

1. Öppna appen i webbläsaren och tillåt webbplatsen att använda kameran när webbläsaren frågar.
2. Kontrollera att kamerabilden visas och att du syns tydligt i bilden.
3. Skriv ett kort namn på gesten i fältet **Namn på gest**, till exempel `vinka` eller `starta`.
4. Tryck **Börja spela in**.
5. Gör gesten framför kameran. Vänta tills appen hunnit fånga några bildrutor.
6. Tryck **Avsluta & spara gest**. Gesten visas nu i listan över inspelade gester.
7. Gör gesten igen framför kameran. Den igenkända gesten visas i fältet **Igenkänd gest** högst upp.
8. Spela gärna in samma gest flera gånger för bättre täckning. Använd samma namn varje gång och prova små variationer i hastighet eller avstånd.
9. Upprepa stegen med andra gester och olika namn.

**Matchningskänslighet** styr hur lik kamerasekvensen måste vara en inspelad gest. Ett lägre värde är striktare och kan minska felaktiga träffar, men kan också göra att gesten inte känns igen lika ofta. Ett högre värde gör matchningen mer tillåtande. Justera värdet om resultatet ofta visar **Ingen känd gest** eller om appen förväxlar gester.

Kameran behöver fortsätta skicka bilder för att liveigenkänningen ska uppdateras. Inspelningarna sparas lokalt som bildrepresentationer i `recordings/`; originalvideo sparas inte.

## Byta Hugging Face-modell

Standardmodellen anges i `config.json` under `model_id`. Du kan ändra den där eller ange miljövariabeln `HF_MODEL_ID`. Miljövariabeln gäller för den aktuella terminalsessionen och åsidosätter inställningen i konfigurationsfilen.

**Windows PowerShell:**

```powershell
$env:HF_MODEL_ID = "facebook/dinov2-small"
python main.py
```

**macOS eller Linux:**

```bash
export HF_MODEL_ID="facebook/dinov2-small"
python main.py
```

Modellen måste vara kompatibel med `transformers.AutoImageProcessor` och `transformers.AutoModel`, och ge `pooler_output` eller `last_hidden_state`. En godtycklig Hugging Face-modell fungerar alltså inte nödvändigtvis utan vidare.

Varje modell har en separat fil i `recordings/`. Spela in gester på nytt när du byter modell: bildrepresentationer från olika modeller kan inte jämföras med varandra.

## Köra tester

Aktivera den virtuella miljön och kör från projektmappen:

```bash
python -m unittest discover -s tests -v
```

## Felsökning

### `python` eller `py` hittas inte

Kontrollera att Python 3.10 eller senare är installerat. På Windows kan `py --version` fungera även när `python --version` inte gör det. Öppna en ny terminal efter installationen.

### `No module named ...`

Aktivera projektets virtuella miljö och installera paketen igen:

```bash
python -m pip install -r requirements.txt
```

### PowerShell tillåter inte att miljön aktiveras

Använd Kommandotolken och aktivera med `.venv\Scripts\activate.bat`, som visas i installationssteget. Du kan också stänga terminalen och välja en PowerShell-instans vars policy tillåter aktiveringsskript.

### Kameran visas inte

- Kontrollera att webbläsaren har fått kameratillstånd för den lokala appadressen.
- Kontrollera att kameran inte används exklusivt av ett annat program.
- Prova att ladda om sidan eller använda en annan webbläsare.
- Kontrollera att Gradio-appen fortfarande körs i terminalen.

### Modellen laddas inte ner

Kontrollera internetanslutningen och att modellens ID är korrekt. Om modellen kräver åtkomst eller godkännande måste du följa modellens instruktioner på Hugging Face.

### Modellen laddas, men gester känns inte igen tillförlitligt

Försök spela in gesten igen med jämn belysning och en enkel, stillsam bakgrund. Håll handen ungefär lika långt från kameran när du spelar in och testar. Spela gärna in flera exempel av gesten och justera matchningskänsligheten.

## Begränsningar

- Appen använder hela kamerabilden, inte en separat handdetektor. Bakgrund, ljus, avstånd och kameravinkel kan därför påverka resultatet.
- Appen tränar inte om AI-modellen. Den känner igen egna exempel genom att jämföra inspelade sekvenser och kan blanda ihop rörelser som liknar varandra.
- Den valda Hugging Face-modellen är en generell bildmodell, inte en modell som specifikt tränats för dina handgester.
- Liveklassificeringen körs ungefär fyra gånger per sekund. Inferens på CPU kan vara långsam.
- Det finns ännu inget gränssnitt för att ta bort en felaktig inspelning eller exportera/importera gester.
- Vid åtkomst från en annan dator kräver många webbläsare HTTPS för kameratillgång. Lokal körning på samma dator använder normalt loopback-adressen som Gradio visar.
