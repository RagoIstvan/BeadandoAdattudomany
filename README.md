# Animals-10 Képosztályozás (Előtanított és Saját CNN Megközelítés)

Ez a repó a Hugging Face **`Rapidata/Animals-10`** adathalmazán található 10 állatosztály (*Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel*) osztályozására készült projektmunkát tartalmazza[cite: 1, 2].


## A repóban két mappa és külön README-k.

A projekt során két eltérő megközelítés lett megvalósítva mely során (23 554 kép, 10 kiegyensúlyozatlan osztály, stratifikált 70/15/15 Train/Val/Test felosztás, adatszivárgás-mentes előfeldolgozás, OpenCV-s szűrés és feature engineering):

1. **`EloreTanitott/` (`animal.ipynb` + `README.md`) – Előtanított modell (Transfer Learning):**
   - ImageNet-en előtanított **`MobileNetV2`** gerincháló finomhangolása (felső 30 réteg tanítható) kiegészítve a kinyert numerikus meta-jellemzőkkel és extra `Conv2D` / `Dense` rétegekkel.
   - **Célja:** Nagy pontosság és magas F1-score elérése (`96.35%` tesztpontosság, `0.9588` Macro F1).
   - A mappában található `README.md` az előtanított megközelítés részletes leírását és eredményeit tartalmazza.

2. **`Epitett/` (`<sajat_notebook_neve>.ipynb` + `README.md`) – Saját, nulláról épített modell:**
   - Saját felépítésű, kétbemenetű konvolúciós neurális hálózat (7 explicit rejtett réteg: `5 Conv2D + 2 Dense`, plusz a kimeneti réteg; `BatchNormalization`, `GlobalAveragePooling2D`, `Dropout` és `L2` regularizáció), amely videókártya (GPU) hiányában, CPU-n is lefut.
   - **Célja:** Saját architektúra építése és kipróbálása előtanított súlyok nélkül (`75.28%` tesztpontosság, `0.7284` Macro F1).
   - A mappában található `README.md` a saját CNN megvalósítás részletes leírását, a mérési metrikákat és a tévesztési elemzést mutatja be.

A gyökér `README.md` így a projekt átfogó keretét és a két megoldás összehasonlítását foglalja össze, míg az almappákban lévő `README.md` fájlok az egyes projektek önálló dokumentációját adják.

## Repó szerkezete

```text
├── README.md
├── .gitignore
├── EloreTanitott/
│   ├── README.md
│   └── EloreTanitott.ipynb
└── Epitett/
    ├── README.md
    └── Epitett.ipynb