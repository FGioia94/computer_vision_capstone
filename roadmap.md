1. Descrizione del progetto

Titolo di lavoro: Photorealistic Rendering from 3D Playblasts via Diffusion (image-to-image translation, indipendente dalla specie).

Problema: un artista 3D produce un playblast (anteprima del viewport, senza texture né pelo realistici) e vuole vedere come sarebbe un rendering fotorealistico, per qualsiasi creatura.

Input: frame PNG RGBA del playblast, con alpha. Output: immagine realistica che mantiene forma e posa.

Pipeline (mappata sulle specifiche):

Stadio richiesto	Cosa fai
Acquisizione e preprocessing	Normalizzazione e crop a 512×512 con padding, maschera dall'alpha, augmentation, simulatore di playblast per il training
Rappresentazione	Depth stimata da Depth Anything V2 Small (feature apprese) più bordi soft edge opzionali, maschera
Core logic	SD 1.5 + ControlNet depth pre-addestrato, con LoRA fine-tuned da te e prompt automatico (captioner) o scritto dall'utente
Post-processing	Compositing con maschera dilatata e bordo sfumato, color correction, upscaling opzionale
Valutazione	KID/FID, LPIPS/SSIM, IoU della forma, MOS, ablation, analisi per classe

Giustificazione del modello pre-addestrato (da dire all'orale): allenare da zero un generatore realistico in 8 giorni su 12 GB di VRAM non è fattibile. Usi SD + ControlNet per la qualità, e il contributo tuo sta nel simulatore di dati, nel fine-tuning LoRA, nel condizionamento, nel post-processing e nella valutazione.

2. Decisioni già prese
Input dell'app: il playblast 2D, non il modello 3D. Blender serve solo per creare i dati di test.
Training con coppie sintetiche al contrario: foto reale → playblast simulato (input) e foto reale (target).
Depth del condizionamento: sempre quella stimata da Depth Anything, in training e in uso finale. La depth esatta di Blender serve solo per l'analisi, mai nel sistema.
Test set: i turntable Blender, mai usati in training. Se un giorno li usi per allenare, dividi per asset, non per frame.
Normali di Blender: non servono.
Stack: locale su VS Code con la 5070 (PyTorch con CUDA 12.8 o superiore), Colab come riserva.
Scope: 5-6 classi di animali (mammiferi, uccelli, rettili, insetti, pesci, eventualmente anfibi). La generalità viene dal modello base, non dal training.
3. Struttura del repository
repo/
  README.md
  requirements.txt          # versioni fissate
  report/technical_analysis.pdf
  src/
    data/                   # download, pulizia, manifest
    simulator/              # foto -> playblast simulato
    conditioning/           # depth, bordi, maschera
    models/                 # pipeline SD+ControlNet, baseline
    train/                  # LoRA (e ControlNet)
    postprocess/
    eval/                   # metriche, grafici
    app/                    # demo Gradio
  notebooks/
  data/                     # in .gitignore
    photos_raw/  derived/  playblast_real/  manifest.csv  splits/

Mettere data/ e i pesi in .gitignore: il repo pubblico non deve contenere asset o immagini senza licenza di ridistribuzione.

4. Roadmap con checklist
Giorno 1: ambiente e baseline sul tuo test
[ ] Repo GitHub, struttura cartelle, venv
[ ] PyTorch con CUDA 12.8+ e verifica torch.cuda.is_available() e capability
[ ] Installare diffusers, transformers, accelerate, peft, opencv-python, lpips, torchmetrics, gradio
[ ] Scaricare SD 1.5 (mirror stable-diffusion-v1-5/stable-diffusion-v1-5, verifica che sia disponibile), ControlNet depth lllyasviel/control_v11f1p_sd15_depth, Depth Anything V2 Small
[ ] Script di baseline: PNG → depth → ControlNet con prompt e controlnet_conditioning_scale ≈ 0.7
[ ] Provare 3-4 frame × 3-4 prompt e annotare i fallimenti
Giorno 2: test set e simulatore
[ ] Scegliere 8-12 asset per il test (un mammifero, uccello, rettile, pesce, insetto, ragno, creatura fantastica) e non toccarli più
[ ] Sottocampionare i turntable (12 frame per asset) e organizzare le cartelle
[ ] Tabella degli asset: nome, classe, autore, licenza, fonte (serve per l'etica)
[ ] Simulatore di playblast in 5 passi: maschera, depth smussata, shading Lambert, colore semplificato (k-means in LAB, k = 3-6), sfondo grigio sfumato con ombra
[ ] Randomizzare luce, k, saturazione, scala del rilievo, tono dello sfondo, blur e rumore
[ ] Taratura: 10-15 simulati accanto ai tuoi turntable. Se si distinguono a colpo d'occhio, correggi i parametri (di solito troppo dettaglio, o shading troppo piatto)
Giorno 3: dataset e caption
[ ] Prima un lotto piccolo (50 foto per classe) e solo se il simulatore convince scarichi il resto
[ ] Fonti: Oxford-IIIT Pet, AFHQ, CUB-200, Animals-10, e iNaturalist (solo licenze CC) per rettili, insetti, pesci
[ ] 1.500-2.500 foto totali, circa 300-400 per classe
[ ] Pulizia: un solo animale visibile, risoluzione ≥ 512 px, niente persone in primo piano, sfondo non caotico
[ ] manifest.csv: id, classe, specie, fonte, licenza, caption, split
[ ] Split 80/10/10 deciso una volta sola
[ ] Generare i dati derivati (maschera, playblast simulato, depth dal simulato) e le caption con template più BLIP/Florence-2
Giorno 4: training
[ ] Run piccola per verificare la pipeline (poche centinaia di step)
[ ] LoRA sulla UNet: rango 4-16, SD 1.5 a 512×512, fp16/bf16, gradient checkpointing, batch 1 con gradient accumulation
[ ] Salvare checkpoint e immagini di validazione ogni N step
[ ] Opzionale: fine-tuning leggero del ControlNet sulle coppie, solo se la VRAM e il tempo reggono
[ ] Tenere xformers e bitsandbytes fuori finché non servono, sono fragili su Blackwell
Giorno 5: valutazione e ablation
[ ] Script di valutazione unico che produce tabelle e grafici
[ ] Configurazioni a confronto: baseline classico o Pix2Pix minimo, ControlNet base, + LoRA, + ControlNet fine-tuned (se fatto)
[ ] Ablation: scala del condizionamento, control_guidance_end (0.6-0.8), con e senza LoRA, depth da sola o con bordi soft
[ ] Post-processing: compositing con maschera dilatata e bordo sfumato, color correction
[ ] Esperimento di generalità: una classe tenuta fuori dal training
Giorno 6: test reali, fallimenti, demo
[ ] Inferenza su tutto il test Blender
[ ] Mini human study (8-10 persone, voto 1-5 sul realismo, ordine casuale e cieco)
[ ] Failure analysis con immagini: pelo lungo, zampe e antenne sottili, anatomie insolite, creature fantastiche, scala sbagliata, domain gap
[ ] Demo Gradio (extra): carica PNG, prompt manuale o automatico, slider di intensità
Giorno 7: documenti
[ ] PDF tecnico (max 10 pagine): problema, metodologia, risultati con tabelle e grafici, analisi dei fallimenti, etica
[ ] README completo: titolo e panoramica, setup e istruzioni, descrizione di pipeline e architettura, riassunto dei risultati, link a Colab se usato
[ ] requirements.txt con versioni fissate
[ ] Commenti e pulizia del codice
Giorno 8: buffer
[ ] Rieseguire tutto da zero in un ambiente pulito
[ ] Controllo licenze e file in repo pubblico
[ ] Preparare l'orale
5. Valutazione
KID (più affidabile con pochi campioni) e FID contro foto reali della stessa classe
LPIPS, SSIM, PSNR sul test simulato, dove hai la ground truth
Preservazione della forma: IoU tra maschera dell'input e segmentazione dell'output, con tolleranza di qualche pixel (il pelo esce dalla sagoma per costruzione)
MOS con human study
Per classe, non solo medie globali
Fallimenti documentati con esempi
6. Checklist delle specifiche
[ ] Python con OpenCV, PyTorch, scikit-learn o simili
[ ] Codice modulare e commentato
[ ] Modello pre-addestrato giustificato e combinato con logica custom
[ ] Valutazione con metriche appropriate (per la generazione: FID/KID o analisi qualitativa)
[ ] Repo pubblico con PDF, README, requirements
[ ] PDF: problema, metodologia, risultati, fallimenti, etica
[ ] Extra: demo web, ottimizzazione, approccio multimodale
7. Etica da trattare nel PDF
Licenze di dataset, SD 1.5 e asset 3D (citarle una per una)
Bias di specie e razze sottorappresentate
Possibile uso improprio di immagini realistiche generate
Copyright degli artisti dei modelli 3D e dei fotografi iNaturalist
Privacy: foto con persone escluse dal dataset
8. Rischi e piani B
Il simulatore non somiglia ai playblast veri: semplifica di più il colore e aumenta la randomizzazione. Piano B: LoRA di solo stile sulle foto, senza coppie.
Training instabile o troppo lento: abbassa il numero di step e consegna comunque la baseline.
PyTorch non vede la 5070: usa Colab per il training.
Poco tempo: se salta tutto il resto, consegni baseline + valutazione + documenti.
9. Priorità se il tempo stringe
Baseline funzionante con test set e valutazione
LoRA e ablation
Failure analysis, PDF e README
Demo Gradio, ControlNet fine-tuned, estensione video (da escludere per prime)