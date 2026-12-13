# Animals-10 Képosztályozás Multimodális Konvolúciós Neurális Hálózattal

## 1. A projekt célja
A projekt célja a Hugging Face `Rapidata/Animals-10` adathalmazán található 10 állatosztály (*Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel*) felismerése egy nulláról (from scratch) épített, kétbemenetű konvolúciós neurális hálózattal (CNN)[cite: 4]. A megoldás kezeli az adathalmaz fő kihívásait: az **osztály-kiegyensúlyozatlanságot (class imbalance)** és az **adatszivárgás-mentes (leakage-free) Train / Validation / Test felosztást**.

## 2. Felhasznált technológiák
- **Nyelv és mélytanulási keretrendszer:** Python 3, TensorFlow / Keras
- **Képfeldolgozás és adatelemzés:** OpenCV (`cv2`), NumPy, Scikit-learn, Hugging Face `datasets`
- **Vizualizáció:** Matplotlib, Seaborn

## 3. A megvalósítás lépései
1. **Adattisztítás és Szűrés:**
  - Sérült vagy túl kisméretű (`< 32x32 px`) képek kiszűrése.
  - OpenCV alapú minőségellenőrzés: homályos képek (Laplacian variancia `< 30.0`), valamint túl sötét (`< 15.0`) vagy kiégett (`> 245.0`) képek eltávolítása (23 554 képből 23 535 tiszta kép maradt).
2. **Feature Engineering és Normalizálás:**
  - 4 új numerikus jellemző kinyerése: eredeti képarány, átlagos fényerő, kontraszt és Canny-élsűrűség.
  - A képek `[0, 1]` tartományba skálázása a modellen belül (`Rescaling(1./255)`), a numerikus jellemzők standardizálása (`StandardScaler` kizárólag a tanítóhalmazra illesztve).
3. **Adatfeltárás (EDA) és Adatfelosztás:**
  - Mintaképek és az osztályok egyenetlen eloszlásának vizualizálása.
  - Stratifikált felosztás **70% Train / 15% Validation / 15% Test** arányban.
  - In-model adataugmentáció (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`) csak tanítás közben, kiegészítve simított osztálysúlyokkal (`class_weight`).
4. **Modellarchitektúra és Tanítás:**
  - Mivel a futtatási környezetben nem állt rendelkezésre dedikált GPU (CPU mód), a modell 96×96-os képfelbontással, saját építésű hibrid CNN architektúrával (7 explicit rejtett réteg: `5 Conv2D + 2 Dense`, plusz a kimeneti réteg) került tanításra, `GlobalAveragePooling2D`, `Concatenate`, `BatchNormalization` és `Dropout` rétegekkel.
  - `EarlyStopping` (`val_loss`, `patience=4`, `restore_best_weights=True`) és `ReduceLROnPlateau` callbackek használata.

## 4. Eredmények (Teszthalmaz – 3531 kép)
- **Teszt Accuracy:** `75.28%` (`2658 / 3531` helyes predikció)[cite: 4]
- **Macro F1-Score:** `0.7284`[cite: 4]
- **Weighted F1-Score:** `0.7516`[cite: 4]
- **Kiemelkedő osztályok:** *Spider* (`0.85` F1), *Chicken* (`0.85` F1), *Horse* (`0.76` F1), *Dog* (`0.71` F1)[cite: 4].
- **Leggyakoribb tévesztések:** A vizuálisan hasonló testalkatú állatok és mintázatok keveredése (pl. *Dog* tévesztése *Horse* – 84 kép vagy *Cow* – 44 kép osztályba, illetve *Spider* – 63 kép és *Squirrel* – 37 kép tévesztése *Butterfly* osztályba) a 96×96-os felbontás és az előtanítás hiánya miatt[cite: 4].

## 5. Konklúzió
A 7 rejtett réteges, nulláról épített hibrid CNN stabilan konvergált túltanulás nélkül, és CPU-s környezetben is `75.28%`-os tesztpontosságot (`0.7284` Macro F1) ért el a 10 osztályos feladaton[cite: 4]. További pontosságnövelés magasabb képfelbontással vagy előtanított gerincháló (Transfer Learning, pl. `MobileNetV2`) alkalmazásával érhető el[cite: 4].

